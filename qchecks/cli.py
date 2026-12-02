"""Command line: qchecks {schema fetch, validate, reference, run}."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import manifest as M
from . import report, suite


def _listings(a) -> list[M.Listing]:
    man = M.load(a.manifest)
    if not a.no_validate:
        errs = M.validate(man, a.schema)
        if errs:
            print("manifest does not validate against the provider-manifest schema:", file=sys.stderr)
            for e in errs[:20]:
                print("  " + e, file=sys.stderr)
            sys.exit(2)
    overlay = json.loads(Path(a.overlay).read_text()) if a.overlay else None
    ls = M.listings(man, a.model, base_url_override=a.base_url, overlay=overlay)
    if not ls:
        print("no matching text listings in the manifest", file=sys.stderr)
        sys.exit(2)
    return ls


def cmd_schema_fetch(a) -> int:
    import httpx

    out = Path(a.out) if a.out else M.DEFAULT_SCHEMA_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    r = httpx.get(M.SCHEMA_URL, timeout=30, follow_redirects=True)
    r.raise_for_status()
    json.loads(r.text)  # must be JSON
    out.write_bytes(r.content)
    print(f"saved {out} ({len(r.content)} bytes, sha256 {hashlib.sha256(r.content).hexdigest()})")
    return 0


def cmd_validate(a) -> int:
    errs = M.validate(M.load(a.manifest), a.schema)
    if errs:
        for e in errs:
            print(e)
        return 1
    print("valid")
    return 0


def cmd_reference(a) -> int:
    for L in _listings(a):
        out = a.out if len(a.model or []) <= 1 else f"{a.out}.{L.model_id.replace('/', '_')}"
        n = [0]

        def prog(cid, iid):
            n[0] += 1
            if n[0] % 20 == 0:
                print(f"  {n[0]} items ({cid})", file=sys.stderr)

        cache = suite.record_reference(L, out, only=a.only.split(",") if a.only else None, progress=prog,
                                       samples=a.samples)
        print(f"recorded {len(cache['items'])} items for {L.model_id} -> {out}")
    return 0


def cmd_run(a) -> int:
    ref = suite.load_reference(a.reference)
    rc = 0
    allres = []
    for L in _listings(a):
        sr = suite.run(L, run_seed=a.seed, ref=ref, only=a.only.split(",") if a.only else None)
        print(report.text(sr))
        allres.append((L, sr))
        if sr.verdict != "PASS":
            rc = 1
    if a.json:
        Path(a.json).write_text(json.dumps([sr.to_dict(L) for L, sr in allres], indent=1, ensure_ascii=False))
    if a.md:
        Path(a.md).write_text("\n".join(report.markdown(sr, L) for L, sr in allres))
    return rc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="qchecks", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sf = sub.add_parser("schema", help="fetch RouterPlus's provider-manifest JSON schema")
    sf.add_argument("action", choices=["fetch"])
    sf.add_argument("--out")
    sf.set_defaults(fn=cmd_schema_fetch)

    sv = sub.add_parser("validate", help="validate a manifest against the schema")
    sv.add_argument("manifest")
    sv.add_argument("--schema")
    sv.set_defaults(fn=cmd_validate)

    for name, fn, hlp in (("run", cmd_run, "run the checks"), ("reference", cmd_reference, "record a reference cache")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("manifest")
        s.add_argument("--model", action="append", help="model id(s) to check (default: all text listings)")
        s.add_argument("--base-url", help="override endpoint.base_url (e.g. a staging host)")
        s.add_argument("--overlay", help="JSON with qchecks-only settings (think_off_extra, reasoning, ...)")
        s.add_argument("--schema", help="path to provider-manifest.schema.json")
        s.add_argument("--no-validate", action="store_true")
        s.add_argument("--only", help="comma-separated check ids, e.g. Q1,Q3")
        s.set_defaults(fn=fn)
        if name == "run":
            s.add_argument("--reference", help="reference cache from `qchecks reference`")
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--json")
            s.add_argument("--md")
        else:
            s.add_argument("--out", required=True)
            s.add_argument("--samples", type=int, default=3, help="reference samples per Q7 item (default 3)")
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
