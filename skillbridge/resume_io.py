"""Reading resumes and splitting them into evidence lines.

An "evidence line" is the unit we retrieve and cite: one bullet or sentence of the
resume. Every explanation and every suggested bullet must point back to these lines.
"""
from __future__ import annotations

import io
import re

MIN_WORDS = 4
MAX_WORDS = 40
_BULLET = re.compile(r"^\s*(?:[-*•▪◦●]|\d+[.)])\s*")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9])|\s+[•▪◦●]\s+")


def read_resume(data: bytes, filename: str) -> str:
    """Return plain text from an uploaded PDF or text file."""
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="replace")


def evidence_lines(text: str) -> list[str]:
    """Split resume text into short, citable lines (bullets or sentences)."""
    units: list[str] = []
    for raw in text.splitlines():
        line = _BULLET.sub("", raw).strip()
        if not line:
            continue
        for part in _SENTENCE_SPLIT.split(line):
            words = part.split()
            # Very long blobs (common in scraped resumes) are cut into windows.
            for i in range(0, len(words), MAX_WORDS):
                chunk = " ".join(words[i : i + MAX_WORDS]).strip(" ,;")
                if len(chunk.split()) >= MIN_WORDS and "[REDACTED" not in chunk[:12]:
                    units.append(chunk)
    # De-duplicate while keeping order.
    seen: set[str] = set()
    return [u for u in units if not (u.lower() in seen or seen.add(u.lower()))]
