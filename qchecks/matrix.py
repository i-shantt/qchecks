"""Run the suite many times over a list of configurations and summarise FAIL rates with Wilson intervals.

Used by the Colab real-model notebook (colab/real_model_faults.ipynb) and testable against a mock
endpoint. The caller supplies two callables:

  server_for(cfg)  -> a context manager that starts the endpoint for one configuration and stops it
  listing_for(cfg) -> the Listing to check while that endpoint is up

A configuration is a dict with at least: name, kind (clean | control | fault | grey), fault (text),
predicted (list of check ids). Runs are appended to a JSONL file as they finish, so a timeout or a
crash keeps everything done so far, and a rerun skips (config, seed) pairs already recorded.
"""
from __future__ import annotations

import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from . import checks as C
from . import suite
from .client import ChatClient
from .manifest import Listing
from .stats import wilson

CHECKS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]


def slim(d: dict) -> dict:
    """Drop full replies, keeping a short text only on failed items."""
    for c in d["checks"]:
        items = []
        for it in c.get("items") or []:
            it = dict(it)
            rep = it.pop("reply", None)
            it.pop("ref", None)
            bad = (it.get("structural_ok") is False or it.get("exact") is False or it.get("used_result") is False
                   or it.get("fields_ok") is False or it.get("bad") or it.get("leak") or it.get("correct") is False)
            if rep and bad:
                it["text"] = (rep.get("text") or "")[:200]
            items.append(it)
        c["items"] = items
        c.pop("explanation", None)
    return d


def record_reference_parallel(listing: Listing, out: str | Path, *, workers: int = 4, samples: int = 1,
                              only: list[str] | None = None) -> dict:
    """Like suite.record_reference, with items graded concurrently (for a local server with parallel slots)."""
    client = ChatClient(listing.endpoint)
    tasks = [(cid, item, grade) for cid in (only or list(C.REFERENCE_POOLS))
             for pool_fn, grade in [C.REFERENCE_POOLS[cid]] for item in pool_fn()]

    def one(task):
        cid, item, grade = task
        n = samples if cid == "Q7" else 1
        gs = [C.strip_for_cache(grade(client, item, listing)) for _ in range(n)]
        g = gs[0]
        if n > 1:
            g = {**g, "correct": all(x["correct"] for x in gs), "samples": [x["answer"] for x in gs],
                 "n_correct": sum(x["correct"] for x in gs)}
        return item["id"], g

    try:
        with ThreadPoolExecutor(workers) as ex:
            items = dict(ex.map(one, tasks))
    finally:
        client.close()
    cache = {"meta": {"provider_id": listing.provider_id, "model_id": listing.model_id, "q7_samples": samples,
                      "prompt_tokens": client.prompt_tokens, "completion_tokens": client.completion_tokens,
                      "requests": client.requests}, "items": items}
    Path(out).write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    return cache


def load_runs(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_matrix(configs: list[dict], *, server_for: Callable, listing_for: Callable[[dict], Listing],
               ref: dict | None, seeds: list[int], out_jsonl: str | Path, workers: int = 2,
               deadline: float | None = None, rounds: int = 1, log: Callable[[str], None] = print) -> list[dict]:
    """Run every configuration over `seeds`. Stops starting new runs once time.time() passes `deadline`.

    With rounds > 1 the seeds are split into that many chunks and every configuration gets one chunk per
    round, so a time limit cuts runs from every configuration instead of dropping the last ones whole
    (at the price of one more server start per configuration per round).
    """
    out_jsonl = Path(out_jsonl)
    lock = threading.Lock()
    done = {(r["config"], r["run_seed"]) for r in load_runs(out_jsonl)}
    rounds = max(1, min(rounds, len(seeds)))
    chunks = [seeds[i::rounds] for i in range(rounds)]
    for chunk in chunks:
        for cfg in configs:
            todo = [s for s in chunk if (cfg["name"], s) not in done]
            if not todo:
                continue
            if deadline and time.time() > deadline:
                log(f"time budget reached; skipping {cfg['name']} seeds {todo}")
                continue
            with server_for(cfg):
                L = listing_for(cfg)

                def one(seed, cfg=cfg, L=L):
                    if deadline and time.time() > deadline:
                        return None
                    sr = suite.run(L, run_seed=seed, ref=ref, only=cfg.get("only"))
                    d = slim(sr.to_dict(L))
                    d["config"] = cfg["name"]
                    with lock, open(out_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps(d, ensure_ascii=False) + "\n")
                    fails = [c["id"] for c in d["checks"] if c["status"] in ("FAIL", "ERROR")]
                    log(f"{cfg['name']} seed={seed} {d['verdict']} {fails} {d['seconds']:.0f}s")
                    return d

                with ThreadPoolExecutor(workers) as ex:
                    list(ex.map(one, todo))
    return load_runs(out_jsonl)


def summarize(configs: list[dict], runs: list[dict]) -> dict:
    out = {}
    for cfg in configs:
        rs = [r for r in runs if r["config"] == cfg["name"]]
        if not rs:
            continue
        n = len(rs)
        per = {}
        for q in CHECKS:
            st = [next((c["status"] for c in r["checks"] if c["id"] == q), "not run") for r in rs]
            k = st.count("FAIL")
            per[q] = {"fail_k": k, "error_k": st.count("ERROR"), "n": n, "ci": wilson(k, n),
                      "ran": any(s != "not run" for s in st)}
        suite_k = sum(1 for r in rs if r["verdict"] == "FAIL")
        pred = cfg.get("predicted") or []
        pred_k = sum(1 for r in rs if any(c["status"] == "FAIL" and c["id"] in pred for c in r["checks"]))
        out[cfg["name"]] = {
            "kind": cfg.get("kind"), "fault": cfg.get("fault"), "predicted": pred, "n": n, "checks": per,
            "suite_fail_k": suite_k, "suite_ci": wilson(suite_k, n),
            "predicted_caught_k": pred_k if pred else None,
            "median_seconds": statistics.median(r["seconds"] for r in rs),
            "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in rs),
            "median_completion_tokens": statistics.median(r["completion_tokens"] for r in rs),
            "median_requests": statistics.median(r["requests"] for r in rs),
        }
    return out


def _cell(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{lo:.2f}–{hi:.2f}]"


def markdown(configs: list[dict], summary: dict) -> str:
    lines = ["| Config | Kind | Fault | " + " | ".join(CHECKS) + " | Suite FAIL | Predicted check caught |",
             "|---|---|---|" + "---|" * len(CHECKS) + "---|---|"]
    for cfg in configs:
        c = summary.get(cfg["name"])
        if not c:
            continue
        cells = []
        for q in CHECKS:
            x = c["checks"][q]
            if not x["ran"]:
                cells.append("–")
                continue
            s = _cell(x["fail_k"], x["n"])
            if q in c["predicted"]:
                s = f"**{s}**"
            if x["error_k"]:
                s += f" (+{x['error_k']} err)"
            cells.append(s)
        pred = _cell(c["predicted_caught_k"], c["n"]) if c["predicted"] else "–"
        lines.append(f"| {cfg['name']} | {c['kind']} | {c['fault']} | " + " | ".join(cells)
                     + f" | {_cell(c['suite_fail_k'], c['n'])} | {pred} |")
    lines += ["", "Cells: runs in which the check FAILed / runs, Wilson 95% interval. Bold: predicted check(s).", "",
              "| Config | median s/run | median prompt tok | median completion tok | median requests |",
              "|---|---|---|---|---|"]
    for cfg in configs:
        c = summary.get(cfg["name"])
        if c:
            lines.append(f"| {cfg['name']} | {c['median_seconds']:.0f} | {c['median_prompt_tokens']:,.0f} | "
                         f"{c['median_completion_tokens']:,.0f} | {c['median_requests']:.0f} |")
    return "\n".join(lines) + "\n"
