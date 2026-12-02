"""Server configurations for the seeded-fault matrix. One fault per configuration.

Splits follow HYPOTHESES.md: dev (tuning allowed), heldout (run once after the freeze),
grey (reported, not scored).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    name: str
    split: str                     # dev | heldout | grey
    kind: str                      # clean | control | fault | grey
    fault: str
    quant: str = "Q8_0"
    server_args: list[str] = field(default_factory=list)
    replace_ctx: int | None = None  # server -c instead of the declared 16384
    proxy: list[str] = field(default_factory=list)
    dialect: str = "openai"
    predicted: list[str] = field(default_factory=list)


DECLARED_CTX = 16384

CONFIGS = [
    Config("clean", "dev", "clean", "none"),
    Config("ctl-q6k", "dev", "control", "Q6_K weights (accepted precision)", quant="Q6_K"),
    Config("D1-quant-q2k", "dev", "fault", "Q2_K weights", quant="Q2_K", predicted=["Q7"]),
    Config("D2-tool-parser-off", "dev", "fault", "tool calls returned as raw text",
           proxy=["--tool-calls-as-text"], predicted=["Q1"]),
    Config("D3-ctx-hard", "dev", "fault", "server context 8192 vs declared 16384", replace_ctx=8192,
           predicted=["Q5"]),
    Config("D4-sampling-dropped", "dev", "fault", "temperature/top_p/top_k/seed dropped",
           proxy=["--drop-params", "temperature,top_p,top_k,seed"], predicted=["Q6"]),
    Config("D5-reasoning-leak", "dev", "fault", "reasoning left in content (--reasoning-format none)",
           server_args=["--reasoning-format", "none"], predicted=["Q4"]),
    Config("D6-template-gross", "dev", "fault", "wrong chat template (llama2)",
           server_args=["--chat-template-file", "templates/llama2.jinja"], predicted=["Q1", "Q2", "Q8"]),
    # held-out
    Config("ctl-np2", "heldout", "control", "two parallel slots, ubatch 256",
           server_args=["-np", "2", "-ub", "256"], replace_ctx=2 * DECLARED_CTX),
    Config("ctl-anthropic", "heldout", "control", "suite over the Anthropic-format route", dialect="anthropic"),
    Config("H1-quant-q3ks", "heldout", "fault", "Q3_K_S weights", quant="Q3_K_S", predicted=["Q7"]),
    Config("H2-template-chatml", "heldout", "fault", "plain ChatML template",
           server_args=["--chat-template-file", "templates/chatml-plain.jinja"], predicted=["Q1", "Q2"]),
    Config("H3-ctx-silent-trunc", "heldout", "fault", "prompt silently cut to ~8k tokens",
           proxy=["--truncate-chars", "41000"], predicted=["Q5"]),
    Config("H4-limits-dropped", "heldout", "fault", "stop and max_tokens dropped",
           proxy=["--drop-params", "stop,max_tokens,max_completion_tokens"], predicted=["Q6"]),
    Config("H5-reasoning-stripped", "heldout", "fault", "reasoning_content removed",
           proxy=["--strip-reasoning"], predicted=["Q4"]),
    Config("H6-tool-results-blanked", "heldout", "fault", "tool results sent empty",
           proxy=["--blank-tool-results"], predicted=["Q2"]),
    Config("H7-response-format-dropped", "heldout", "fault", "response_format dropped",
           proxy=["--drop-params", "response_format"], predicted=["Q3"]),
    # grey zone
    Config("grey-q4km", "grey", "grey", "Q4_K_M weights", quant="Q4_K_M"),
    Config("grey-kv-q4", "grey", "grey", "KV cache q4_0", server_args=["-ctk", "q4_0", "-ctv", "q4_0", "-fa", "on"]),
]

BY_NAME = {c.name: c for c in CONFIGS}
