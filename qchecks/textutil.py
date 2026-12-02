"""Deterministic text graders shared by the checks."""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# Markup that belongs to a reasoning channel and should never appear in answer content.
REASONING_MARKERS = ("<think>", "</think>", "<thinking>", "</thinking>", "<|channel|>", "<|start_think|>",
                     "<|end_think|>", "◁think▷", "◁/think▷", "<seed:think>", "</seed:think>")

# Chat-template control tokens that leak when a server renders the wrong template.
TEMPLATE_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "[INST]", "[/INST]", "<|eot_id|>",
                    "<|start_header_id|>", "<start_of_turn>", "<end_of_turn>", "<|assistant|>", "<|user|>",
                    "<|system|>", "<s>", "</s>", "<|end|>", "<tool_call>", "</tool_call>")

_REFUSAL = re.compile(
    r"\b(I\s*(?:can(?:no|')t|cannot|am not able to|'m not able to|won't|will not)\s+(?:help|assist|provide|comply|do that|answer|support)"
    r"|I'm sorry,? but\b|I am sorry,? but\b|As an AI\b|I must decline|against my (?:guidelines|policy))",
    re.IGNORECASE)


def has_reasoning_markup(s: str) -> bool:
    return any(m in s for m in REASONING_MARKERS)


def template_leaks(s: str) -> list[str]:
    return [m for m in TEMPLATE_MARKERS if m in s]


def is_refusal(s: str) -> bool:
    return bool(_REFUSAL.search(s[:400]))


def is_degenerate(s: str) -> bool:
    """Repetition loops: one word 3-gram repeated many times, or one line repeated."""
    words = s.split()
    if len(words) >= 24:
        grams = [" ".join(words[i:i + 3]).lower() for i in range(len(words) - 2)]
        top = max(grams.count(g) for g in set(grams))
        if top >= 6 and top / len(grams) > 0.15:
            return True
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) >= 6 and max(lines.count(x) for x in set(lines)) >= 4:
        return True
    # long runs of one character
    return bool(re.search(r"(.)\1{40,}", s))


def normalize_answer(s: str) -> str:
    """Normalise a short answer for exact-match grading."""
    s = unicodedata.normalize("NFKC", s).strip()
    s = re.sub(r"^(the answer is|answer:|final answer:)\s*", "", s, flags=re.IGNORECASE)
    s = s.strip().strip("*`\"'").strip()
    s = s.splitlines()[0] if s else s
    s = s.rstrip(".!。").strip()
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"^(a|an|the)\s+", "", s)
    # numbers: drop thousands separators and trailing .0
    if re.fullmatch(r"-?[\d,]+(\.\d+)?", s):
        s = s.replace(",", "")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
    return s


def answer_matches(pred: str, gold: str | list[str]) -> bool:
    golds = gold if isinstance(gold, list) else [gold]
    p = normalize_answer(pred)
    return any(p == normalize_answer(g) for g in golds)


def similarity(a: str, b: str) -> float:
    a2, b2 = " ".join(a.split()), " ".join(b.split())
    if not a2 and not b2:
        return 1.0
    return SequenceMatcher(None, a2, b2, autojunk=False).ratio()


def contains_value(text: str, value: str) -> bool:
    """Case-insensitive containment that ignores spacing and thousands separators in numbers."""
    t = text.lower().replace(",", "")
    v = str(value).lower().replace(",", "")
    if v in t:
        return True
    return re.sub(r"\s+", "", v) in re.sub(r"\s+", "", t)
