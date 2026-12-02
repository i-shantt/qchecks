"""Derive the route table used by the simulator from RouterPlus's public catalog.

Input: a saved copy of https://app.routerplus.com/api/models.json (public, no auth; documented at
https://app.routerplus.com/docs/models). Output: one row per (text model, provider) with the live
prompt and completion price per million tokens and the provider's position in `providers[]`.

  curl -s https://app.routerplus.com/api/models.json -o models.json
  python tiebreak/build_table.py models.json tiebreak/routes_2026-12-02.csv
"""
import csv
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
models = json.load(open(src, encoding="utf-8"))["models"]
rows = []
for m in models:
    if m.get("output_modalities") != ["text"] or m.get("enabled") is False:
        continue
    for pos, p in enumerate(m.get("providers") or []):
        price = p.get("pricing_usd_per_million")
        if not price or p.get("enabled") is False or p.get("opt_in"):
            continue
        rows.append({"model_id": m["id"], "provider_id": p["id"], "catalog_position": pos,
                     "prompt_usd_per_m": price["prompt"], "completion_usd_per_m": price["completion"],
                     "self_serve_price": "price_revision" in p, "weights": m.get("weights") or ""})
with open(dst, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} routes, {len({r['model_id'] for r in rows})} text models -> {dst}")
