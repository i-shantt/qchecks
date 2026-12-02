"""Run the seeded-fault matrix against the Anthropic API through the fault proxy (amendment 4).

  python validation/run_matrix.py reference [--model anthropic/claude-haiku-5-5]
  python validation/run_matrix.py run --split dev [--configs a,b] [--repeats 20] [--workers 6] --budget-usd 3
  python validation/run_matrix.py run --split heldout --allow-heldout ...

Needs ANTHROPIC_API_KEY in the environment. Each configuration gets its own proxy process on
127.0.0.1; runs are appended to results/raw/<config>.jsonl and a rerun skips seeds already done.
Spend is tracked from the token counts at the served model's list price, and no new run starts
once --budget-usd is reached.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from configs import BY_NAME, CONFIGS, PRICES, REF_ONLY, REFS, SONNET, HAIKU  # noqa: E402

from qchecks import manifest as M  # noqa: E402
from qchecks import suite  # noqa: E402

MANIFEST = HERE / "manifest.anthropic.json"
OVERLAY = HERE / "overlay.anthropic.json"
RAW = HERE / "results" / "raw"
LOGS = HERE / "logs"
UPSTREAM = "https://api.anthropic.com"
DIRECT = "https://api.anthropic.com/v1"


def listing(model_id: str, base_url: str) -> M.Listing:
    man = M.load(MANIFEST)
    errs = M.validate(man)
    if errs:
        raise SystemExit("manifest invalid: " + "; ".join(errs))
    return M.listings(man, [model_id], base_url_override=base_url, overlay=json.loads(OVERLAY.read_text()))[0]


def served_model(cfg) -> str:
    if "--serve-model" in cfg.proxy:
        return cfg.proxy[cfg.proxy.index("--serve-model") + 1]
    return listing(cfg.model, DIRECT).endpoint.model


def cost(model: str, pt: int, ct: int) -> float:
    p, c = PRICES[model]
    return (p * pt + c * ct) / 1e6


def slim(d: dict) -> dict:
    """Keep run results small enough to commit: drop full replies except a short text on failures."""
    for c in d["checks"]:
        items = []
        for it in c.get("items") or []:
            it = dict(it)
            rep = it.pop("reply", None)
            it.pop("ref", None)
            bad = (it.get("structural_ok") is False or it.get("exact") is False or it.get("used_result") is False
                   or it.get("fields_ok") is False or it.get("bad") or it.get("leak") or it.get("correct") is False
                   or it.get("reasoning_present") is False)
            if rep and bad:
                it["text"] = rep.get("text", "")[:200]
                if rep.get("tool_calls"):
                    it["tool_calls"] = rep["tool_calls"]
            items.append(it)
        c["items"] = items
        c.pop("explanation", None)
    return d


def start_proxy(cfg, port: int) -> subprocess.Popen:
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"proxy-{cfg.name}.log", "w")
    p = subprocess.Popen([sys.executable, str(HERE / "faultproxy.py"), "--upstream", UPSTREAM, "--port", str(port),
                          *cfg.proxy], stdout=log, stderr=subprocess.STDOUT)
    import httpx
    for _ in range(50):
        try:
            httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=2)
            return p
        except httpx.TransportError:
            time.sleep(0.2)
    p.kill()
    raise SystemExit(f"proxy for {cfg.name} did not start")


def cmd_reference(a) -> None:
    for model in a.model or [HAIKU, SONNET]:
        out = HERE / REFS[model]
        if out.exists() and not a.force:
            print(f"{out.name} exists; the reference is recorded once (use --force to overwrite)")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        L = listing(model, DIRECT)
        t0 = time.monotonic()
        cache = suite.record_reference(L, out, only=REF_ONLY[model], samples=3)
        m = cache["meta"]
        usd = cost(L.endpoint.model, m["prompt_tokens"], m["completion_tokens"])
        print(f"{model}: {len(cache['items'])} items, {m['requests']} requests, {m['prompt_tokens']}+"
              f"{m['completion_tokens']} tokens, ${usd:.4f}, {time.monotonic() - t0:.0f}s")


def done_seeds(cfg) -> set[int]:
    p = RAW / f"{cfg.name}.jsonl"
    if not p.exists():
        return set()
    return {json.loads(l)["run_seed"] for l in p.read_text().splitlines() if l.strip()}


def cmd_run(a) -> None:
    cfgs = [BY_NAME[n] for n in a.configs.split(",")] if a.configs else [c for c in CONFIGS if c.split == a.split]
    if any(c.split == "heldout" for c in cfgs) and not a.allow_heldout:
        raise SystemExit("held-out configurations need --allow-heldout (only after the 'Freeze thresholds' commit)")
    RAW.mkdir(parents=True, exist_ok=True)
    refs = {m: suite.load_reference(HERE / p) for m, p in REFS.items() if (HERE / p).exists()}
    jobs, procs, lock = [], [], threading.Lock()
    spent = [0.0]
    try:
        for i, cfg in enumerate(cfgs):
            todo = [s for s in cfg.seeds[: a.repeats] if s not in done_seeds(cfg)]
            if not todo:
                continue
            if cfg.model not in refs:
                raise SystemExit(f"no reference cache for {cfg.model}; run `reference` first")
            port = a.base_port + i
            procs.append(start_proxy(cfg, port))
            L = listing(cfg.model, f"http://127.0.0.1:{port}/v1")
            jobs += [(cfg, L, s) for s in todo]
        print(f"{len(jobs)} runs over {len(procs)} proxies", flush=True)

        def one(cfg, L, seed):
            if spent[0] >= a.budget_usd:
                return cfg, seed, None
            sr = suite.run(L, run_seed=seed, ref=refs[cfg.model], only=cfg.only)
            d = slim(sr.to_dict(L))
            d["config"] = cfg.name
            d["served_model"] = served_model(cfg)
            d["cost_usd_actual"] = cost(d["served_model"], d["prompt_tokens"], d["completion_tokens"])
            with lock:
                spent[0] += d["cost_usd_actual"]
                with open(RAW / f"{cfg.name}.jsonl", "a") as f:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
            return cfg, seed, d

        # interleave configurations so a budget stop leaves every configuration partly done
        jobs.sort(key=lambda j: (j[2] % 1000, j[0].name))
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(one, *j) for j in jobs]
            for f in as_completed(futs):
                cfg, seed, d = f.result()
                if d is None:
                    continue
                fails = [c["id"] for c in d["checks"] if c["status"] in ("FAIL", "ERROR")]
                print(f"{cfg.name} seed={seed} {d['verdict']} {fails} {d['seconds']:.0f}s "
                      f"${d['cost_usd_actual']:.4f} total ${spent[0]:.3f}", flush=True)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=10)
    print(f"spent ${spent[0]:.4f} (list prices, from token counts)")


def main() -> None:
    import signal
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))   # so `finally` stops the proxies
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--model", action="append", choices=[HAIKU, SONNET])
    r.add_argument("--force", action="store_true")
    r.set_defaults(fn=cmd_reference)
    m = sub.add_parser("run")
    m.add_argument("--split", choices=["dev", "heldout"], default="dev")
    m.add_argument("--configs")
    m.add_argument("--repeats", type=int, default=20)
    m.add_argument("--workers", type=int, default=6)
    m.add_argument("--base-port", type=int, default=8700)
    m.add_argument("--budget-usd", type=float, required=True)
    m.add_argument("--allow-heldout", action="store_true")
    m.set_defaults(fn=cmd_run)
    a = p.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set")
    a.fn(a)


if __name__ == "__main__":
    main()
