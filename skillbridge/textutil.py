"""Small text helpers shared by the keyword baseline and the offline fake model."""
from __future__ import annotations

import re

STOP = set(
    "a an the and or of to in for with on at by is are be as from that this your our you we will must have has "
    "using use strong experience years year plus nice preferred required ability able work working team role "
    "including etc all any can who what job candidate candidates position company new well across within more "
    "other per such into their they them it its not but if also may should would about".split()
)


def tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z+/#.-]*", text.lower())
    return {w.rstrip(".s") if len(w) > 4 else w.rstrip(".") for w in words if w not in STOP and len(w) > 1}


def overlap(a: str, b: str) -> float:
    """Share of a's content tokens that also appear in b."""
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta) if ta else 0.0
