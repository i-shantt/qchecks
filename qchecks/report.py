"""Render a suite result in the style of RouterPlus's conformance table (C1 to C7)."""
from __future__ import annotations

from .manifest import Listing
from .suite import SuiteResult


def markdown(sr: SuiteResult, listing: Listing | None = None, explain: bool = True) -> str:
    lines = [f"## qchecks report: `{sr.provider_id}` / `{sr.model_id}`", "",
             f"Run seed {sr.run_seed}, started {sr.started}. Verdict: **{sr.verdict}**.", ""]
    lines += ["| Check | Requirement | Result | Evidence |", "|---|---|---|---|"]
    for r in sr.results:
        res = r.status + ("" if r.applicability == "required" else f" ({r.applicability})")
        lines.append(f"| {r.id} {r.name} | {r.requirement} | {res} | {r.summary} |")
    cost = listing.cost_usd(sr.prompt_tokens, sr.completion_tokens) if listing else None
    lines += ["", f"{sr.requests} requests, {sr.prompt_tokens:,} prompt + {sr.completion_tokens:,} completion tokens, "
              f"{sr.seconds:.0f} s" + (f", ${cost:.4f} at the declared price." if cost is not None else ".")]
    lines += ["", "PASS/FAIL apply to parameters the manifest declares. A check on an undeclared parameter runs as "
              "a probe and reports INFO. N/A means the manifest rules the check out."]
    if explain:
        lines += ["", "### What each check is for", ""]
        for r in sr.results:
            if r.explanation:
                lines.append(f"- **{r.id}.** {r.explanation}")
    return "\n".join(lines) + "\n"


def text(sr: SuiteResult) -> str:
    out = [f"{sr.provider_id}/{sr.model_id}  seed={sr.run_seed}  verdict={sr.verdict}"]
    for r in sr.results:
        out.append(f"  {r.id:<3} {r.status:<6} {r.summary}")
    out.append(f"  {sr.requests} requests, {sr.prompt_tokens}+{sr.completion_tokens} tokens, {sr.seconds:.1f}s")
    return "\n".join(out)
