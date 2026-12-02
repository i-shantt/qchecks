"""Dry-run the Colab notebook end to end against the mock llama-server (no GPU, no downloads)."""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "colab" / "real_model_faults.ipynb"


def test_notebook_dry_run(tmp_path, monkeypatch, capsys):
    nb = json.loads(NB.read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)
    monkeypatch.setenv("QCHECKS_COLAB_WORK", str(tmp_path))
    monkeypatch.setenv("QCHECKS_MOCK_SERVER_CMD", f"{sys.executable} {ROOT / 'tests' / 'mock_llama_server.py'}")
    g = {"__name__": "__main__"}
    exec(code[0], g)
    g.update(DRY_RUN=True, QCHECKS_SOURCE="installed", REPEATS=1, WORKERS=2, TIME_BUDGET_MIN=10)
    for src in code[1:]:
        exec(src, g)
    res = json.loads((tmp_path / "out" / "qchecks_colab_results.json").read_text())
    s = res["summary"]
    assert len(res["runs"]) == len(g["CONFIGS"])
    assert s["clean-q8_0"]["suite_fail_k"] == 0
    for name in ("no-jinja", "wrong-template", "ctx-half"):
        assert s[name]["predicted_caught_k"] == 1, name
    assert (tmp_path / "out" / "qchecks_colab_results.md").read_text().startswith("# qchecks Colab")
