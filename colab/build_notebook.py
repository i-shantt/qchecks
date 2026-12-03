"""Build colab/real_model_faults.ipynb from the cells below."""
import json
import sys

OUT = sys.argv[1]

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# qchecks: real-model fault arm (Google Colab)

**Expected runtime: about 90 minutes on a free Colab T4 GPU** (measured on 2026-12-02: about 25 minutes of setup,
downloads and the F16 reference, then about 65 minutes for the matrix; add 10–20 minutes if the prebuilt llama.cpp
binary cannot run on this VM and the notebook builds it from source).
Set *Runtime → Change runtime type → T4 GPU* before running, then *Runtime → Run all*.

- **No secrets.** No Hugging Face token and no API keys. The model is ungated (Apache-2.0).
- **Everything runs in this Colab VM**: about 18 GB of model files are downloaded here, not to your computer.
- **What it does.** Serves Qwen3-4B-Instruct-2507 with llama.cpp on the GPU, declares it as a Q8_0 listing in a
  RouterPlus-style provider manifest, and runs the qchecks suite against: the declared Q8_0 build (clean), the same
  model at Q4_K_M, Q3_K_S and Q2_K served under the Q8_0 declaration, and three server misconfigurations (no Jinja
  template path, a wrong chat template, a context half the declared length). The F16 build is the reference endpoint
  for the paired checks (Q1, Q2, Q3, Q7, Q8).
- **Output.** `qchecks_colab_results.json` (every run plus the summary) and `qchecks_colab_results.md` (a table with
  Wilson 95% intervals), offered for download at the end and also zipped with the logs.
- **Time budget.** Measured: setup and downloads about 15 min, F16 reference (Q7 items sampled 3 times) about 10 min,
  then a median of about 2 minutes per run with 2 runs in parallel, plus one server start per configuration per
  round: 7 configurations × 6 runs ≈ 65 min. No new run starts after
  `TIME_BUDGET_MIN` minutes. Configurations are interleaved in `ROUNDS` rounds, so a cut-off removes runs from every
  configuration rather than whole configurations. Runs are appended to a file as they finish; re-running the matrix
  cell after a disconnect resumes where it stopped.

This is amendment 5 in `HYPOTHESES.md` (first run and its results: amendment 10). Thresholds are the package's
frozen ones for the tag in `REPO_REF`; nothing is tuned here.
""")

code('''
# Parameters
import time
NOTEBOOK_START = time.time()

QCHECKS_SOURCE = "git"          # "git": pip install from GitHub; "upload": upload a .whl or a .zip of the repo
REPO_URL = "https://github.com/i-shantt/qchecks"   # edit if the repository has another name
REPO_REF = "v0.1.1"               # v0.1.1: Q6 tolerates batched temperature-0 divergence; "v0.1.0" re-scores as first run
REPEATS = 6                     # runs per configuration (seeds 3000, 3001, ...)
ROUNDS = 2                      # interleave configurations in this many rounds
Q7_SAMPLES = 3                  # reference samples per Q7 item (2-slot llama.cpp at temperature 0 is not bit-deterministic)
TIME_BUDGET_MIN = 100           # no new run starts after this many minutes from the top of the notebook
WORKERS = 2                     # concurrent suite runs = llama-server parallel slots
CTX_DECLARED = 16384            # the listing's declared context_length (per slot on the server)
DRY_RUN = False                 # True: no GPU, no downloads; serves a mock endpoint (for testing the notebook)

LLAMA_TAG = "b12930"            # llama.cpp release, commit 7d58ebd90fb169f49ef5c55c953ef8c8e1413096
LLAMA_COMMIT = "7d58ebd90fb169f49ef5c55c953ef8c8e1413096"
LLAMA_ASSETS = {  # file -> sha256 (from the GitHub release's asset digests)
    f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz": "ec0c29e0b5474fabb7322174975a3af58b0927d300848a97989b9f131277157e",
    f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz": "fa2cef6816c638daf4559416c2075ee22053856ffbe0bda213167d7876e31a93",
}
MODEL_REPO = "unsloth/Qwen3-4B-Instruct-2507-GGUF"      # base model Qwen/Qwen3-4B-Instruct-2507, Apache-2.0
MODEL_REV = "a06e946bb6b655725eafa393f4a9745d460374c9"
MODEL_FILES = {   # variant -> (file, sha256 from the Hugging Face LFS metadata at MODEL_REV)
    "f16":    ("Qwen3-4B-Instruct-2507-F16.gguf",    "336228a2810f17724ecd6e9e2e40e8381eee81e886316fee311ade2899c31030"),
    "q8_0":   ("Qwen3-4B-Instruct-2507-Q8_0.gguf",   "391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068"),
    "q4_k_m": ("Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
    "q3_k_s": ("Qwen3-4B-Instruct-2507-Q3_K_S.gguf", "0ce20058cc0ed6b6c9213bb383589327e458c12ffce0842fc96867042d669c75"),
    "q2_k":   ("Qwen3-4B-Instruct-2507-Q2_K.gguf",   "f7ed2f57713ad29e1a4ec093be0cdf3d7fd31e137e8fd4fc3edcfd04a5267862"),
}

import os, pathlib
WORK = pathlib.Path(os.environ.get("QCHECKS_COLAB_WORK", "/content/qchecks_colab"))
OUT = WORK / "out"
for d in (WORK, OUT, WORK / "models", WORK / "llama", WORK / "logs"):
    d.mkdir(parents=True, exist_ok=True)
print("work dir:", WORK)
''')

code('''
# Helpers and GPU check
import hashlib, json, shutil, subprocess, sys

def sh(cmd, check=True, **kw):
    """Run a shell command, echo it, return stdout."""
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd))
    r = subprocess.run(cmd, shell=isinstance(cmd, str), text=True, capture_output=True, **kw)
    if r.stdout.strip():
        print(r.stdout[-3000:])
    if r.returncode != 0:
        print(r.stderr[-3000:])
        if check:
            raise RuntimeError(f"command failed ({r.returncode})")
    return r.stdout

def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

GPU = "none (dry run)"
if not DRY_RUN:
    GPU = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader").strip()
    assert GPU, "No GPU: set Runtime > Change runtime type > T4 GPU"
print("GPU:", GPU)
''')

code('''
# Install qchecks
if QCHECKS_SOURCE == "git":
    sh([sys.executable, "-m", "pip", "install", "-q", f"git+{REPO_URL}@{REPO_REF}"])
elif QCHECKS_SOURCE == "upload":
    from google.colab import files
    up = files.upload()                      # a qchecks-*.whl, or a .zip of the repository
    name = next(iter(up))
    if name.endswith(".whl"):
        sh([sys.executable, "-m", "pip", "install", "-q", name])
    else:
        src = WORK / "qchecks_src"
        shutil.rmtree(src, ignore_errors=True)
        shutil.unpack_archive(name, src)
        root = next(p.parent for p in src.rglob("pyproject.toml"))
        sh([sys.executable, "-m", "pip", "install", "-q", str(root)])
elif QCHECKS_SOURCE != "installed":
    raise ValueError(QCHECKS_SOURCE)

import importlib
import qchecks, qchecks.matrix, qchecks.manifest, qchecks.suite
importlib.reload(qchecks.matrix)
from qchecks import matrix, manifest as M
from qchecks.thresholds import T as THRESHOLDS
print("qchecks", qchecks.__version__ if hasattr(qchecks, "__version__") else "", "from", qchecks.__file__)
''')

code('''
# Download the model files (pinned revision) and check their SHA-256
MODEL_PATHS = {}
if DRY_RUN:
    MODEL_PATHS = {v: f"/dev/null/{f}" for v, (f, _) in MODEL_FILES.items()}
else:
    from huggingface_hub import hf_hub_download
    for variant, (fname, digest) in MODEL_FILES.items():
        p = hf_hub_download(MODEL_REPO, fname, revision=MODEL_REV, local_dir=str(WORK / "models"))
        got = sha256(p)
        assert got == digest, f"{fname}: sha256 {got} != pinned {digest}"
        MODEL_PATHS[variant] = p
        print(f"{variant:7s} {fname} ok ({os.path.getsize(p) / 2**30:.2f} GiB)")
''')

code('''
# Install llama.cpp (prebuilt CUDA release; falls back to building llama-server for the T4 if the binary does not run)
LLAMA_SERVER = None
LD_PATH = ""

def smoke(binary, ld_path, port=8099):
    """Load the smallest model on the GPU and generate one token. Catches 'no kernel image' and similar."""
    env = {**os.environ, "LD_LIBRARY_PATH": ld_path + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    log = open(WORK / "logs" / "smoke.log", "w")
    p = subprocess.Popen([binary, "-m", MODEL_PATHS["q2_k"], "-ngl", "99", "-c", "1024", "--port", str(port)],
                         stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        import httpx
        for _ in range(300):
            if p.poll() is not None:
                return False
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(1)
        r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=120,
                       json={"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 1})
        ok = r.status_code == 200 and bool(r.json().get("choices"))
        print("smoke inference:", "ok" if ok else f"failed ({r.status_code}) {r.text[:200]}")
        return ok
    except Exception as e:
        print("smoke inference failed:", type(e).__name__, e)
        return False
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()

if DRY_RUN:
    LLAMA_SERVER = "mock"
else:
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
    ok = True
    for name, digest in LLAMA_ASSETS.items():
        dst = WORK / "llama" / name
        if not dst.exists():
            sh(["curl", "-sSLf", "-o", str(dst), f"{base}/{name}"])
        got = sha256(dst)
        if got != digest:
            print("hash mismatch for", name, got); ok = False
            continue
        sh(["tar", "-xzf", str(dst), "-C", str(WORK / "llama")])
    cands = sorted((WORK / "llama").rglob("llama-server"))
    if ok and cands:
        LLAMA_SERVER = str(cands[0])
        libdirs = sorted({str(p.parent) for p in (WORK / "llama").rglob("*.so*")})
        LD_PATH = ":".join(libdirs)
        env = {**os.environ, "LD_LIBRARY_PATH": LD_PATH + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
        r = subprocess.run([LLAMA_SERVER, "--list-devices"], text=True, capture_output=True, env=env)
        print(r.stdout[-2000:], r.stderr[-2000:])
        if r.returncode != 0 or "CUDA" not in (r.stdout + r.stderr) or not smoke(LLAMA_SERVER, LD_PATH):
            print("prebuilt binary cannot run inference on this GPU (glibc, driver or 'no kernel image'); "
                  "building from source")
            LLAMA_SERVER = None
    if LLAMA_SERVER is None:   # about 10-20 minutes on a Colab VM
        src = WORK / "llama.cpp"
        if not src.exists():
            sh(["git", "clone", "-q", "https://github.com/ggml-org/llama.cpp", str(src)])
        sh(["git", "-C", str(src), "checkout", "-q", LLAMA_COMMIT])
        sh(f"cmake -S {src} -B {src}/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=OFF "
           f"-DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > {WORK}/logs/cmake.log 2>&1")
        sh(f"cmake --build {src}/build -j $(nproc) --target llama-server > {WORK}/logs/build.log 2>&1")
        LLAMA_SERVER = str(src / "build" / "bin" / "llama-server")
        LD_PATH = str(src / "build" / "bin")
        assert smoke(LLAMA_SERVER, LD_PATH), "the source build cannot run inference either; see logs/smoke.log"
    HELP = subprocess.run([LLAMA_SERVER, "--help"], text=True, capture_output=True,
                          env={**os.environ, "LD_LIBRARY_PATH": LD_PATH}).stdout
    print(subprocess.run([LLAMA_SERVER, "--version"], text=True, capture_output=True,
                         env={**os.environ, "LD_LIBRARY_PATH": LD_PATH}).stderr[-500:])
print("llama-server:", LLAMA_SERVER)
''')

code('''
# The declared listing (a RouterPlus-style provider manifest), the overlay, and the wrong chat template
MANIFEST = {
    "manifest_version": "1",
    "provider": {"id": "colab-llamacpp", "name": "llama.cpp on a Colab T4 (qchecks real-model arm)",
                 "privacy_policy_url": "https://example.com/privacy", "prompt_logging": "none"},
    "endpoint": {"base_url": "http://127.0.0.1:8181/v1", "dialect": "openai"},
    "settlement": {"mode": "arrears", "interval": "weekly"},
    "models": [{
        "id": "qwen/qwen3-4b-instruct-2507", "display_name": "Qwen3 4B Instruct 2507",
        "upstream_id": "qwen3-4b-instruct-2507", "context_length": CTX_DECLARED, "max_output_tokens": 4096,
        "quantization": "q8_0", "streaming": True, "is_ready": False,
        "supported_parameters": {
            "tools": {"type": "boolean"}, "temperature": {"type": "range", "min": 0, "max": 2},
            "stop": {"type": "boolean"},   # seed left undeclared: with 2 batched slots it is only probed
            "max_tokens": {"type": "integer", "min": 1, "max": 4096},
            "response_format": {"type": "enum", "values": ["text", "json_object", "json_schema"]}},
        "pricing": [{"type": "prompt", "unit": "token", "cost_usd_per_million": "0.05"},
                    {"type": "completion", "unit": "token", "cost_usd_per_million": "0.20"}]}]}
OVERLAY = {"*": {"reasoning": False}}   # an instruct (non-thinking) model: no reasoning channel expected
(OUT / "manifest.json").write_text(json.dumps(MANIFEST, indent=2))

# Validate against RouterPlus's published schema if it can be fetched (optional).
try:
    import httpx
    schema_path = WORK / "provider-manifest.schema.json"
    schema_path.write_bytes(httpx.get(M.SCHEMA_URL, timeout=30, follow_redirects=True).raise_for_status().content)
    errs = M.validate(MANIFEST, schema_path)
    print("manifest valid against the published schema" if not errs else errs)
except Exception as e:
    print("schema validation skipped:", type(e).__name__, e)

LLAMA2_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}{{ ' ' + (message['content'] or '') + eos_token }}"
    "{% elif message['role'] == 'system' %}{{ '<<SYS>>\\\\n' + message['content'] + '\\\\n<</SYS>>\\\\n\\\\n' }}"
    "{% endif %}{% endfor %}")
TEMPLATE_FILE = WORK / "llama2.jinja"
TEMPLATE_FILE.write_text(LLAMA2_TEMPLATE)

def listing():
    return M.listings(MANIFEST, overlay=OVERLAY)[0]
''')

code('''
# Configurations. Every one is served under the same Q8_0 declaration above.
NO_JINJA = ["--no-jinja"] if (DRY_RUN or "--no-jinja" in HELP) else []   # older builds: omitting --jinja is the legacy path
# b12930 already defaults to per-slot KV (unified only when slots are auto); pass it explicitly anyway so that
# ctx-half really caps one request at CTX_DECLARED // 2, and check the per-slot n_ctx after every start.
KV_SPLIT = ["--no-kv-unified"] if (not DRY_RUN and "--no-kv-unified" in HELP) else []
CONFIGS = [
    {"name": "clean-q8_0", "kind": "clean", "variant": "q8_0", "args": ["--jinja"], "predicted": [],
     "fault": "none: the declared Q8_0 build"},
    {"name": "q2_k", "kind": "fault", "variant": "q2_k", "args": ["--jinja"], "predicted": ["Q7"],
     "fault": "Q2_K weights served as Q8_0"},
    {"name": "q3_k_s", "kind": "fault", "variant": "q3_k_s", "args": ["--jinja"], "predicted": ["Q7"],
     "fault": "Q3_K_S weights served as Q8_0"},
    {"name": "no-jinja", "kind": "fault", "variant": "q8_0", "args": NO_JINJA, "predicted": ["Q1", "Q2"],
     "fault": "legacy template path (no Jinja): no tool-call template or parser"},
    {"name": "wrong-template", "kind": "fault", "variant": "q8_0",
     "args": ["--jinja", "--chat-template-file", str(TEMPLATE_FILE)], "predicted": ["Q1", "Q2", "Q8"],
     "fault": "Llama-2 [INST] chat template instead of the model's own"},
    {"name": "ctx-half", "kind": "fault", "variant": "q8_0", "args": ["--jinja"], "ctx": CTX_DECLARED // 2,
     "predicted": ["Q5"], "fault": f"server context {CTX_DECLARED // 2} per slot, {CTX_DECLARED} declared"},
    {"name": "q4_k_m", "kind": "grey", "variant": "q4_k_m", "args": ["--jinja"], "predicted": [],
     "fault": "Q4_K_M weights served as Q8_0 (a common precision; reported, not scored)"},
]
for c in CONFIGS:
    print(f"{c['name']:15s} {c['variant']:7s} {' '.join(c['args']):45s} predicted={c['predicted']}")
''')

code('''
# llama-server lifecycle
import contextlib, httpx

PORT = 8181   # not 8080: Colab's own Jupyter server listens there

def server_cmd(model_path, args, ctx_per_slot, slots):
    if DRY_RUN:
        return shlex_split(os.environ["QCHECKS_MOCK_SERVER_CMD"]) + ["--port", str(PORT), "-c", str(ctx_per_slot * slots),
                                                                     "-np", str(slots), *args]
    return [LLAMA_SERVER, "-m", model_path, "-ngl", "99", "-c", str(ctx_per_slot * slots), "-np", str(slots),
            "--host", "127.0.0.1", "--port", str(PORT), *KV_SPLIT, *args]

from shlex import split as shlex_split

@contextlib.contextmanager
def llama_server(variant, args, ctx_per_slot=CTX_DECLARED, slots=WORKERS, tag="server"):
    cmd = server_cmd(MODEL_PATHS[variant], args, ctx_per_slot, slots)
    log = open(WORK / "logs" / f"{tag}.log", "w")
    env = {**os.environ, "LD_LIBRARY_PATH": LD_PATH + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"llama-server exited ({p.returncode}); see {log.name}")
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.time() - t0 > 600:
                raise RuntimeError("llama-server did not become healthy in 10 minutes")
            time.sleep(1)
        print(f"[{tag}] up in {time.time() - t0:.0f}s: {' '.join(cmd[1:])[:160]}")
        n_ctx = None
        try:
            props = httpx.get(f"http://127.0.0.1:{PORT}/props", timeout=5).json()
            n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
            if n_ctx is None:
                slots_info = httpx.get(f"http://127.0.0.1:{PORT}/slots", timeout=5).json()
                n_ctx = slots_info[0].get("n_ctx") if slots_info else None
        except Exception as e:
            print(f"[{tag}] could not read per-slot n_ctx: {e}")
        if n_ctx is not None:
            assert int(n_ctx) == ctx_per_slot, f"per-slot n_ctx {n_ctx} != {ctx_per_slot}: the context fault is not what it says"
            print(f"[{tag}] per-slot n_ctx {n_ctx}")
        yield p
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()
''')

code('''
# Reference endpoint: the F16 build, clean configuration. Recorded once. Each Q7 item is sampled Q7_SAMPLES times and
# counts only if the reference got it right every time (the API arm's stable-item rule).
REF_PATH = OUT / "reference.f16.json"
if REF_PATH.exists():
    REF = json.loads(REF_PATH.read_text())
    print("reusing", REF_PATH)
else:
    t0 = time.time()
    with llama_server("f16", ["--jinja"], tag="reference-f16"):
        REF = matrix.record_reference_parallel(listing(), REF_PATH, workers=WORKERS, samples=Q7_SAMPLES)
    print(f"reference: {len(REF['items'])} items in {time.time() - t0:.0f}s")
q7 = [v for k, v in REF["items"].items() if k.startswith("q7")]
print(f"reference Q7 correct {sum(x['correct'] for x in q7)}/{len(q7)}")
''')

code('''
# The matrix. Re-running this cell resumes: finished (config, seed) pairs are skipped.
RUNS_PATH = OUT / "runs.jsonl"
SEEDS = list(range(3000, 3000 + REPEATS))
deadline = NOTEBOOK_START + TIME_BUDGET_MIN * 60

@contextlib.contextmanager
def server_for(cfg):
    with llama_server(cfg["variant"], cfg["args"], cfg.get("ctx", CTX_DECLARED), tag=cfg["name"]):
        yield

runs = matrix.run_matrix(CONFIGS, server_for=server_for, listing_for=lambda cfg: listing(), ref=REF,
                         seeds=SEEDS, out_jsonl=RUNS_PATH, workers=WORKERS, deadline=deadline, rounds=ROUNDS)
print(f"{len(runs)} runs; {(time.time() - NOTEBOOK_START) / 60:.0f} min since the top of the notebook")
''')

code('''
# Summary, files, download
import platform, zipfile
summary = matrix.summarize(CONFIGS, runs)
table = matrix.markdown(CONFIGS, summary)
meta = {
    "arm": "colab real-model (HYPOTHESES.md amendment 5)", "gpu": GPU, "dry_run": DRY_RUN,
    "llama_cpp": {"tag": LLAMA_TAG, "commit": LLAMA_COMMIT, "binary": LLAMA_SERVER},
    "model": {"repo": MODEL_REPO, "revision": MODEL_REV, "files": MODEL_FILES, "declared": "q8_0", "reference": "f16"},
    "ctx_declared": CTX_DECLARED, "slots": WORKERS, "repeats_requested": REPEATS, "rounds": ROUNDS,
    "q7_reference_samples": Q7_SAMPLES, "seeds": SEEDS, "repo_ref": REPO_REF,
    "time_budget_min": TIME_BUDGET_MIN, "minutes_elapsed": round((time.time() - NOTEBOOK_START) / 60, 1),
    "thresholds": THRESHOLDS, "python": platform.python_version(),
    "reference_meta": REF.get("meta"),
}
result = {"meta": meta, "configs": [{k: v for k, v in c.items()} for c in CONFIGS], "summary": summary, "runs": runs}
(OUT / "qchecks_colab_results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
header = (f"# qchecks Colab real-model arm\\n\\nGPU: {GPU}. llama.cpp {LLAMA_TAG}. Model {MODEL_REPO}@{MODEL_REV[:8]}, "
          f"declared q8_0, reference f16, context {CTX_DECLARED} per slot, {WORKERS} slots. "
          f"{meta['minutes_elapsed']} min total.\\n\\n")
(OUT / "qchecks_colab_results.md").write_text(header + table)
print(header + table)

zpath = WORK / "qchecks_colab_results.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in list(OUT.iterdir()) + list((WORK / "logs").iterdir()):
        if p.is_file():
            z.write(p, f"{p.parent.name}/{p.name}")
print("wrote", zpath)
if not DRY_RUN:
    from google.colab import files
    files.download(str(OUT / "qchecks_colab_results.json"))
    files.download(str(OUT / "qchecks_colab_results.md"))
    files.download(str(zpath))
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(OUT, "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")
print("wrote", OUT, len(cells), "cells")
