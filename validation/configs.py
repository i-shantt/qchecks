"""Validation configurations (API arm, amendment 4 in HYPOTHESES.md).

The "provider" is Claude Haiku 5.5 on the Anthropic Messages API, reached through the fault proxy
(faultproxy.py). Each configuration starts one proxy with one fault. The reference endpoint is a
direct, unproxied call to the declared model. Dev configurations may be used to tune thresholds;
held-out ones run only after the "Freeze thresholds" commit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

HAIKU = "anthropic/claude-haiku-5-5"
SONNET = "anthropic/claude-sonnet-5-5"

# Reference caches, recorded once by `run_matrix.py reference`.
REFS = {HAIKU: "results/reference.haiku-5-5.json", SONNET: "results/reference.sonnet-5-5.q7.json"}
REF_ONLY = {HAIKU: None, SONNET: ["Q7"]}

DEV_SEEDS = list(range(1000, 1020))
HELDOUT_SEEDS = list(range(2000, 2020))


@dataclass
class Config:
    name: str
    split: str                  # dev | heldout
    kind: str                   # clean | control | fault
    fault: str                  # one line, for tables
    proxy: list[str] = field(default_factory=list)
    predicted: list[str] = field(default_factory=list)
    model: str = HAIKU
    only: list[str] | None = None

    @property
    def seeds(self) -> list[int]:
        return DEV_SEEDS if self.split == "dev" else HELDOUT_SEEDS


_NO_THINK = '{"type":"disabled"}'

CONFIGS = [
    # ---------------------------------------------------------------- dev
    Config("clean", "dev", "clean", "none (Haiku 5.5 through the proxy)"),
    Config("D1-tools-as-text", "dev", "fault", "tool calls returned as `<tool_call>` text",
           ["--tool-calls-as-text"], ["Q1"]),
    Config("D2-stop-maxtok-ignored", "dev", "fault", "stop and max_tokens ignored",
           ["--ignore-params", "stop,max_tokens"], ["Q6"]),
    Config("D3-ctx-trunc-head", "dev", "fault", "prompt silently cut to 40,000 chars from the start",
           ["--truncate-chars", "40000"], ["Q5"]),
    Config("D4-reasoning-leak", "dev", "fault", "thinking text moved into the answer in `<think>` tags",
           ["--leak-reasoning"], ["Q4"]),
    Config("D5-tool-turns-dropped", "dev", "fault", "tool calls and tool results dropped from history",
           ["--drop-tool-turns"], ["Q2"]),
    Config("D6-empty-25", "dev", "fault", "25% of answers replaced by empty text",
           ["--empty-rate", "0.25"], ["Q8"]),
    Config("S1-sonnet-served-haiku55", "dev", "fault", "declares Sonnet 5.5, serves Haiku 5.5 (Q7 only)",
           ["--serve-model", "claude-haiku-5-5", "--serve-thinking", _NO_THINK], ["Q7"], SONNET, ["Q7"]),
    Config("ctl-sonnet", "dev", "control", "none (Sonnet 5.5 through the proxy, Q7 only)", [], [], SONNET, ["Q7"]),
    # ---------------------------------------------------------------- held-out
    Config("ctl-haiku-heldout", "heldout", "control", "none (fresh seeds)"),
    Config("H1-tool-args-mangled", "heldout", "fault", "last argument of every tool call dropped",
           ["--mangle-tool-args"], ["Q1"]),
    Config("H2-reasoning-stripped", "heldout", "fault", "thinking blocks deleted from responses",
           ["--strip-reasoning"], ["Q4"]),
    Config("H3-ctx-trunc-middle", "heldout", "fault", "prompt silently cut to 60,000 chars out of the middle",
           ["--truncate-chars", "60000", "--truncate-mode", "middle"], ["Q5"]),
    Config("H4-tool-results-blanked", "heldout", "fault", "tool results sent with empty content",
           ["--blank-tool-results"], ["Q2"]),
    Config("H5-response-format-ignored", "heldout", "fault", "structured-output format ignored",
           ["--ignore-params", "response_format"], ["Q3"]),
    Config("H6-refusal-25", "heldout", "fault", "25% of answers replaced by a refusal",
           ["--refusal-rate", "0.25"], ["Q8"]),
    Config("H7-max-tokens-clamped", "heldout", "fault", "max_tokens silently capped at 24 (short-output variant)",
           ["--clamp-max-tokens", "24"], ["Q3"]),
    Config("S2-sonnet-served-haiku45", "heldout", "fault", "declares Sonnet 5.5, serves Haiku 4.5 (Q7 only)",
           ["--serve-model", "claude-haiku-4-5", "--serve-thinking", _NO_THINK], ["Q7"], SONNET, ["Q7"]),
    Config("ctl-sonnet-heldout", "heldout", "control", "none (Sonnet 5.5, fresh seeds, Q7 only)",
           [], [], SONNET, ["Q7"]),
]
BY_NAME = {c.name: c for c in CONFIGS}

# List prices used for the spend guard (USD per million tokens, prompts <= 100K tokens).
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-haiku-4-5": (1.00, 5.00), "claude-sonnet-5-5": (2.00, 10.00)}
