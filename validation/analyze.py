"""Summarise the matrix: per check x configuration FAIL rate with Wilson 95% intervals."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from configs import CONFIGS  # noqa: E402

from qchecks.stats import wilson  # noqa: E402

CHECKS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]
RAW = HERE / "results" / "raw"


def cell(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{lo:.2f}–{hi:.2f}]"


def main() -> None:
    out = {"configs": {}}
    rows = []
    for cfg in CONFIGS:
        p = RAW / f"{cfg.name}.jsonl"
        if not p.exists():
            continue
        runs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        n = len(runs)
        per = {}
        for q in CHECKS:
            st = [next((c["status"] for c in r["checks"] if c["id"] == q), "not run") for r in runs]
            per[q] = {"fail_k": st.count("FAIL"), "error_k": st.count("ERROR"), "n": n,
                      "ci": wilson(st.count("FAIL"), n)}
        suite_k = sum(1 for r in runs if r["verdict"] == "FAIL")
        pred_k = sum(1 for r in runs if any(c["status"] == "FAIL" and c["id"] in cfg.predicted for c in r["checks"]))
        out["configs"][cfg.name] = {
            "split": cfg.split, "kind": cfg.kind, "fault": cfg.fault, "predicted": cfg.predicted, "n": n,
            "suite_fail_k": suite_k, "suite_fail_rate": suite_k / n, "suite_ci": wilson(suite_k, n),
            "predicted_caught_k": pred_k if cfg.predicted else None, "checks": per,
            "median_seconds": statistics.median(r["seconds"] for r in runs),
            "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in runs),
            "median_completion_tokens": statistics.median(r["completion_tokens"] for r in runs),
            "median_cost_usd": statistics.median(r.get("cost_usd_actual", r.get("cost_usd_at_declared_price") or 0) for r in runs),
            "full_suite": cfg.only is None, "total_cost_usd": sum(r.get("cost_usd_actual", 0) for r in runs), "model": cfg.model,
            "median_requests": statistics.median(r["requests"] for r in runs),
        }
        rows.append(cfg)
    (HERE / "results" / "summary.json").write_text(json.dumps(out, indent=1))

    lines = ["| Config | Split | Fault | " + " | ".join(CHECKS) + " | Suite FAIL | Predicted check caught |",
             "|---|---|---|" + "---|" * len(CHECKS) + "---|---|"]
    for cfg in rows:
        c = out["configs"][cfg.name]
        cells = []
        for q in CHECKS:
            if cfg.only and q not in cfg.only:
                cells.append("–")
                continue
            k, n = c["checks"][q]["fail_k"], c["checks"][q]["n"]
            s = cell(k, n)
            if q in cfg.predicted:
                s = f"**{s}**"
            if c["checks"][q]["error_k"]:
                s += f" (+{c['checks'][q]['error_k']} err)"
            cells.append(s)
        pred = cell(c["predicted_caught_k"], c["n"]) if cfg.predicted else "–"
        lines.append(f"| {cfg.name} | {cfg.split} | {cfg.fault} | " + " | ".join(cells)
                     + f" | {cell(c['suite_fail_k'], c['n'])} | {pred} |")
    lines += ["", "Cells: runs in which the check FAILed / runs, with Wilson 95% interval. Bold: the check(s) "
              "predicted in HYPOTHESES.md to catch that fault.", "",
              "| Config | Checks run | median s/run | median prompt tok | median completion tok | median requests | median $/run (served model, list price) |",
              "|---|---|---|---|---|---|---|"]
    for cfg in rows:
        c = out["configs"][cfg.name]
        lines.append(f"| {cfg.name} | {','.join(cfg.only) if cfg.only else 'Q1-Q8'} | {c['median_seconds']:.0f} | {c['median_prompt_tokens']:,.0f} | "
                     f"{c['median_completion_tokens']:,.0f} | {c['median_requests']:.0f} | {c['median_cost_usd']:.4f} |")
    (HERE / "results" / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
