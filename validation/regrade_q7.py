"""Re-derive Q7 status (and the suite verdict) of recorded dev runs under the frozen Q7 threshold.

Amendment 8 changed q7_max_net_regressions from 2 to 1 after the dev runs. Q7's decision depends only
on its recorded metrics (wrong answers and agreement on stable items), so no request is re-sent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from qchecks.thresholds import T  # noqa: E402

for p in sorted((HERE / "results" / "raw").glob("*.jsonl")):
    runs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not runs or runs[0].get("run_seed", 0) >= 2000:
        continue
    changed = 0
    for d in runs:
        for c in d["checks"]:
            if c["id"] != "Q7" or c["status"] not in ("PASS", "FAIL"):
                continue
            m = c["metrics"]
            fail = bool(m.get("stable_items")) and (m["agreement"] < T["q7_min_agreement"]
                                                   or m["regressions"] > T["q7_max_net_regressions"])
            new = "FAIL" if fail else "PASS"
            if new != c["status"]:
                c["status"] = new
                c["regraded_amendment_8"] = True
                changed += 1
        st = [c["status"] for c in d["checks"]]
        d["verdict"] = "FAIL" if "FAIL" in st else "INCOMPLETE" if "ERROR" in st else "PASS"
    p.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in runs))
    print(f"{p.name}: {changed} Q7 statuses changed")
