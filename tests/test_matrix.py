"""qchecks.matrix against a mock endpoint served over real HTTP on localhost (no model)."""
from __future__ import annotations

import contextlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from faultproxy import Faults  # noqa: E402
from fake_server import Oracle  # noqa: E402

from qchecks import manifest as M  # noqa: E402
from qchecks import matrix  # noqa: E402

MANIFEST = json.loads((ROOT / "tests" / "fixtures" / "oracle_manifest.json").read_text())
OVERLAY = json.loads((ROOT / "tests" / "fixtures" / "oracle_overlay.json").read_text())


@contextlib.contextmanager
def serve(oracle: Oracle):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if oracle.faults:
                body = oracle.faults.request(body)
            status, data = oracle.answer(body)
            if status == 200 and oracle.faults:
                data = oracle.faults.response(data)
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()


def test_matrix_end_to_end(tmp_path):
    configs = [
        {"name": "clean", "kind": "clean", "fault": "none", "predicted": []},
        {"name": "tools-as-text", "kind": "fault", "fault": "tool calls as text", "predicted": ["Q1"],
         "faults": Faults(tool_calls_as_text=True)},
        {"name": "ctx-short", "kind": "fault", "fault": "context 4k", "predicted": ["Q5"], "context_limit": 4000},
    ]
    port = {}

    @contextlib.contextmanager
    def server_for(cfg):
        with serve(Oracle(faults=cfg.get("faults"), context_limit=cfg.get("context_limit", 10**9))) as p:
            port["p"] = p
            yield

    def listing_for(cfg):
        return M.listings(MANIFEST, base_url_override=f"http://127.0.0.1:{port['p']}/v1", overlay=OVERLAY)[0]

    with serve(Oracle()) as p:
        ref_listing = M.listings(MANIFEST, base_url_override=f"http://127.0.0.1:{p}/v1", overlay=OVERLAY)[0]
        ref = matrix.record_reference_parallel(ref_listing, tmp_path / "ref.json", workers=4)
    assert len(ref["items"]) > 300
    out = tmp_path / "runs.jsonl"
    runs = matrix.run_matrix(configs, server_for=server_for, listing_for=listing_for, ref=ref, seeds=[1, 2], rounds=2,
                             out_jsonl=out, workers=2, log=lambda s: None)
    assert len(runs) == 6
    # resume: nothing left to do
    assert len(matrix.run_matrix(configs, server_for=server_for, listing_for=listing_for, ref=ref, seeds=[1, 2],
                                 out_jsonl=out, log=lambda s: None)) == 6
    s = matrix.summarize(configs, runs)
    assert s["clean"]["suite_fail_k"] == 0
    assert s["tools-as-text"]["predicted_caught_k"] == 2 and s["ctx-short"]["predicted_caught_k"] == 2
    md = matrix.markdown(configs, s)
    assert "| clean |" in md and "**2/2" in md
