"""Run the suite against one listing, and record a reference cache."""
from __future__ import annotations

import datetime as _dt
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import checks as C
from .client import ChatClient
from .manifest import Listing

ALL = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]


@dataclass
class SuiteResult:
    provider_id: str
    model_id: str
    run_seed: int
    started: str
    results: list[C.CheckResult] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def verdict(self) -> str:
        st = [r.status for r in self.results]
        if C.FAIL in st:
            return "FAIL"
        if C.ERROR in st:
            return "INCOMPLETE"
        return "PASS"

    @property
    def prompt_tokens(self) -> int:
        return sum(r.prompt_tokens for r in self.results)

    @property
    def completion_tokens(self) -> int:
        return sum(r.completion_tokens for r in self.results)

    @property
    def requests(self) -> int:
        return sum(r.requests for r in self.results)

    def to_dict(self, listing: Listing | None = None) -> dict:
        d = {"provider_id": self.provider_id, "model_id": self.model_id, "run_seed": self.run_seed,
             "started": self.started, "verdict": self.verdict, "seconds": round(self.seconds, 2),
             "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
             "requests": self.requests, "checks": [r.to_dict() for r in self.results]}
        if listing is not None:
            d["cost_usd_at_declared_price"] = listing.cost_usd(self.prompt_tokens, self.completion_tokens)
        return d


def run(listing: Listing, *, run_seed: int = 0, ref: dict | None = None, only: list[str] | None = None,
        client: ChatClient | None = None, thresholds: dict | None = None) -> SuiteResult:
    own = client is None
    client = client or ChatClient(listing.endpoint)
    ctx = C.Ctx(client=client, listing=listing, run_seed=run_seed, ref=ref)
    if thresholds:
        ctx.thresholds.update(thresholds)
    sr = SuiteResult(listing.provider_id, listing.model_id, run_seed,
                     _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
    t0 = time.monotonic()
    if listing.chat_api == "responses":
        # RouterPlus calls these listings on the provider's Responses API (POST /responses). qchecks 0.1
        # speaks Chat Completions and Anthropic Messages only, so it reports the listing as unsupported
        # instead of testing a route the gateway never uses.
        for cid in only or ALL:
            sr.results.append(C.CheckResult(cid, C.NAMES[cid], C.ERROR, "", applicability="n/a",
                                            summary="unsupported: chat_api \"responses\" (qchecks 0.1 does not "
                                                    "speak the Responses API)"))
        sr.seconds = time.monotonic() - t0
        if own:
            client.close()
        return sr
    try:
        for cid in only or ALL:
            try:
                sr.results.append(C.RUNNERS[cid](ctx))
            except Exception as e:  # a crashing check must not hide the others
                sr.results.append(C.CheckResult(cid, C.NAMES[cid], C.ERROR, "", summary=f"{type(e).__name__}: {e}"))
    finally:
        if own:
            client.close()
    sr.seconds = time.monotonic() - t0
    return sr


def record_reference(listing: Listing, out: str | Path, *, only: list[str] | None = None,
                     client: ChatClient | None = None, progress=None, samples: int = 3) -> dict:
    """Grade every pool item on the reference endpoint and save the outcomes (Q7 items `samples` times)."""
    own = client is None
    client = client or ChatClient(listing.endpoint)
    cache = {"meta": {"provider_id": listing.provider_id, "model_id": listing.model_id,
                      "recorded": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                      "q7_samples": samples},
             "items": {}}
    try:
        for cid in only or list(C.REFERENCE_POOLS):
            pool_fn, grade = C.REFERENCE_POOLS[cid]
            n = samples if cid == "Q7" else 1
            for item in pool_fn():
                gs = [C.strip_for_cache(grade(client, item, listing)) for _ in range(n)]
                g = gs[0]
                if n > 1:   # Q7: "correct" means correct in every sample (amendment 4)
                    g = {**g, "correct": all(x["correct"] for x in gs), "samples": [x["answer"] for x in gs],
                         "n_correct": sum(x["correct"] for x in gs)}
                cache["items"][item["id"]] = g
                if progress:
                    progress(cid, item["id"])
        cache["meta"].update(prompt_tokens=client.prompt_tokens, completion_tokens=client.completion_tokens,
                             requests=client.requests)
    finally:
        if own:
            client.close()
    Path(out).write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    return cache


def load_reference(path: str | Path | None) -> dict | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))
