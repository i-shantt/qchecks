"""Run the seeded-fault matrix: for each configuration start llama-server (and the fault proxy if
needed), run the suite N times with fixed seeds, and append one JSON line per run.

Environment:
  LLAMA_BIN       directory containing llama-server and llama-quantize (llama.cpp build b12930)
  QCHECKS_MODELS  directory containing Qwen3-1.7B-Q8_0.gguf; derived quants are written here

Usage:
  python validation/run_matrix.py reference              # record the CPU reference cache once
  python validation/run_matrix.py run clean D1-quant-q2k --runs 20
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from configs import BY_NAME, DECLARED_CTX, Config  # noqa: E402

from qchecks import manifest as M  # noqa: E402
from qchecks import suite  # noqa: E402

BASE_GGUF = "Qwen3-1.7B-Q8_0.gguf"
RESULTS = HERE / "results"
RAW = RESULTS / "raw"
REF_PATH = RESULTS / "reference.cpu-q8_0.json"
LOGS = HERE / "logs"
MIN_FREE_GIB = 12.0


def bin_dir() -> Path:
    return Path(os.environ["LLAMA_BIN"])


def models_dir() -> Path:
    return Path(os.environ["QCHECKS_MODELS"])


def free_gib() -> float:
    return shutil.disk_usage(models_dir()).free / 2**30


def model_file(quant: str) -> Path:
    if quant == "Q8_0":
        return models_dir() / BASE_GGUF
    out = models_dir() / f"Qwen3-1.7B-{quant}.from-Q8_0.gguf"
    if out.exists():
        return out
    # keep one derived quant on disk at a time
    for old in models_dir().glob("Qwen3-1.7B-*.from-Q8_0.gguf"):
        old.unlink()
    if free_gib() - 1.5 < MIN_FREE_GIB:
        raise SystemExit(f"refusing to quantize: free space {free_gib():.2f} GiB would drop below {MIN_FREE_GIB} GiB")
    subprocess.run([str(bin_dir() / "llama-quantize"), "--allow-requantize", str(models_dir() / BASE_GGUF),
                    str(out), quant], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server on :{port} exited with {proc.returncode}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server on :{port} not healthy after {timeout}s")


def start_server(cfg: Config, port: int, log: Path, cpu: bool = False) -> subprocess.Popen:
    args = [str(bin_dir() / "llama-server"), "-m", str(model_file(cfg.quant)), "--host", "127.0.0.1",
            "--port", str(port), "-c", str(cfg.replace_ctx or DECLARED_CTX), "--jinja", "--alias", "qwen3-1.7b"]
    if "-np" not in cfg.server_args:
        args += ["-np", "1"]
    if cpu:
        args += ["-ngl", "0", "--device", "none"]
    args += [str(HERE / a) if a.endswith(".jinja") else a for a in cfg.server_args]
    log.parent.mkdir(parents=True, exist_ok=True)
    f = open(log, "w")
    f.write(" ".join(Path(a).name if a.startswith("/") else a for a in args) + "\n")
    f.flush()
    p = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    wait_health(port, p)
    return p


def start_proxy(cfg: Config, port: int, upstream: int, log: Path) -> subprocess.Popen:
    args = [sys.executable, str(HERE / "faultproxy.py"), "--upstream", f"http://127.0.0.1:{upstream}",
            "--port", str(port), *cfg.proxy]
    p = subprocess.Popen(args, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    wait_health(port, p)
    return p


def stop(p: subprocess.Popen | None) -> None:
    if p and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def listing_for(port: int, dialect: str = "openai") -> M.Listing:
    man = M.load(HERE / "manifest.local.json")
    if dialect != "openai":
        man = copy.deepcopy(man)
        man["endpoint"]["dialect"] = dialect
    overlay = json.loads((HERE / "overlay.local.json").read_text())
    return M.listings(man, base_url_override=f"http://127.0.0.1:{port}/v1", overlay=overlay)[0]


def slim(d: dict) -> dict:
    """Keep run results small enough to commit: drop full replies except a short text on failures."""
    for c in d["checks"]:
        items = []
        for it in c.get("items") or []:
            it = dict(it)
            rep = it.pop("reply", None)
            it.pop("ref", None)
            bad = (it.get("structural_ok") is False or it.get("exact") is False or it.get("used_result") is False
                   or it.get("fields_ok") is False or it.get("bad") or it.get("leak") or it.get("correct") is False)
            if rep and bad:
                it["text"] = rep.get("text", "")[:200]
                if rep.get("tool_calls"):
                    it["tool_calls"] = rep["tool_calls"]
            items.append(it)
        c["items"] = items
        c.pop("explanation", None)
    return d


def cmd_reference(a) -> None:
    cfg = BY_NAME["clean"]
    LOGS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if REF_PATH.exists() and not a.force:
        raise SystemExit(f"{REF_PATH} exists; the reference is recorded once (use --force to overwrite)")
    p = start_server(cfg, 8095, LOGS / "reference-cpu.server.log", cpu=True)
    try:
        L = listing_for(8095)
        t0 = time.time()
        cache = suite.record_reference(L, REF_PATH, progress=lambda cid, iid: print(cid, iid, flush=True))
        cache["meta"]["backend"] = "llama.cpp b12930, CPU (-ngl 0 --device none), Qwen3-1.7B-Q8_0"
        cache["meta"]["seconds"] = round(time.time() - t0, 1)
        REF_PATH.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
        print(f"recorded {len(cache['items'])} items in {cache['meta']['seconds']} s")
    finally:
        stop(p)


def cmd_run(a) -> None:
    ref = suite.load_reference(REF_PATH)
    if ref is None:
        raise SystemExit("record the reference first")
    RAW.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    for name in a.configs:
        cfg = BY_NAME[name]
        if cfg.split == "heldout" and not a.allow_heldout:
            raise SystemExit(f"{name} is held-out; pass --allow-heldout only after the freeze commit")
        n = a.runs or (40 if cfg.name == "clean" else 20)
        out = RAW / f"{name}.jsonl"
        done = set()
        if out.exists():
            done = {json.loads(l)["run_seed"] for l in out.read_text().splitlines() if l.strip()}
        todo = [a.seed_base + i for i in range(n) if a.seed_base + i not in done]
        if not todo:
            print(f"{name}: nothing to do")
            continue
        srv = prx = None
        try:
            if cfg.proxy:
                srv = start_server(cfg, 8091, LOGS / f"{name}.server.log")
                prx = start_proxy(cfg, 8090, 8091, LOGS / f"{name}.proxy.log")
            else:
                srv = start_server(cfg, 8090, LOGS / f"{name}.server.log")
            L = listing_for(8090, cfg.dialect)
            for s in todo:
                sr = suite.run(L, run_seed=s, ref=ref, only=a.only.split(",") if a.only else None)
                d = slim(sr.to_dict(L))
                d.update(config=name, split=cfg.split, kind=cfg.kind)
                with out.open("a") as f:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
                fails = [c["id"] for c in d["checks"] if c["status"] == "FAIL"]
                print(f"{name} seed={s} verdict={d['verdict']} fail={fails} {d['seconds']:.0f}s", flush=True)
        finally:
            stop(prx)
            stop(srv)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--force", action="store_true")
    r.set_defaults(fn=cmd_reference)
    m = sub.add_parser("run")
    m.add_argument("configs", nargs="+")
    m.add_argument("--runs", type=int, default=0)
    m.add_argument("--seed-base", type=int, default=1000)
    m.add_argument("--only")
    m.add_argument("--allow-heldout", action="store_true")
    m.set_defaults(fn=cmd_run)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
