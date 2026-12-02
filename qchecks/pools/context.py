"""Haystack and needles for Q5 (effective context length)."""
from __future__ import annotations

import random

_SUBJ = ["The archivist", "A ferry captain", "The committee", "An old clockmaker", "The night shift", "A botanist",
         "The village council", "A courier", "The orchestra", "A surveyor", "The bakery", "A lighthouse keeper"]
_VERB = ["catalogued", "repaired", "discussed", "measured", "painted", "delivered", "inspected", "described",
         "planted", "rehearsed", "counted", "sketched"]
_OBJ = ["the brass instruments", "a stack of letters", "the northern orchard", "three wooden crates",
        "the harbor lamps", "an unfinished map", "the winter schedule", "a row of beehives", "the station clock",
        "the river stones", "a box of old photographs", "the garden gate"]
_TAIL = ["before the rain arrived.", "while the market opened.", "without much fuss.", "during the long afternoon.",
         "as the bells rang twice.", "after the tide went out.", "near the old bridge.", "in the quiet hours.",
         "with considerable care.", "despite the fog."]

VAULTS = ["amber", "cobalt", "crimson", "jade", "ivory", "onyx", "saffron", "teal"]


def filler(n_chars: int, seed: int) -> str:
    rng = random.Random(seed)
    out, size = [], 0
    while size < n_chars:
        s = f"{rng.choice(_SUBJ)} {rng.choice(_VERB)} {rng.choice(_OBJ)} {rng.choice(_TAIL)}"
        out.append(s)
        size += len(s) + 1
    return " ".join(out)[:n_chars]


def build(n_chars: int, seed: int) -> tuple[str, str, dict]:
    """Return (haystack with needles, question, {folder colour: number})."""
    rng = random.Random(seed * 7919 + 1)
    names = rng.sample(VAULTS, 3)
    codes = {v: str(rng.randint(100000, 999999)) for v in names}
    depths = [rng.uniform(0.02, 0.10), rng.uniform(0.45, 0.55), rng.uniform(0.85, 0.92)]
    text = filler(n_chars, seed)
    pieces, last = [], 0
    for v, d in zip(names, depths):
        cut = text.rfind(". ", 0, int(len(text) * d)) + 2
        cut = max(cut, last)
        pieces.append(text[last:cut])
        pieces.append(f"The catalogue number of the {v} folder is {codes[v]}. ")
        last = cut
    pieces.append(text[last:])
    hay = "".join(pieces)
    # Amendment 6: "access codes for vaults" tripped a safety classifier on one seed; neutral wording.
    q = (f"\n\nThe text above mentions catalogue numbers for three folders: {names[0]}, {names[1]} and {names[2]}. "
         f"What are the three numbers? Answer in the form '{names[0]}: NUMBER, {names[1]}: NUMBER, {names[2]}: NUMBER'.")
    return hay, q, codes
