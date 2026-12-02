"""Re-derive graded outcomes in the reference cache from its cached replies after a grader fix.

No request is re-sent. Used once, for amendment 3 (Q3 string-field grader), see HYPOTHESES.md.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from qchecks.pools import structured  # noqa: E402

path = HERE / "results" / "reference.cpu-q8_0.json"
cache = json.loads(path.read_text())
pool = {i["id"]: i for i in structured.q3_pool()}
changed = 0
for iid, g in cache["items"].items():
    if not iid.startswith("q3-") or not g["structural_ok"]:
        continue
    new = structured.fields_correct(json.loads(g["reply"]["text"].strip()), pool[iid]["gold"])
    if new != g["fields_ok"]:
        g["fields_ok"], g["why"] = new, "" if new else g["why"]
        changed += 1
cache["meta"].setdefault("regraded", []).append("Q3 fields_ok re-derived from cached replies (amendment 3)")
path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
print(f"Q3 outcomes changed: {changed}")
