"""PII detection and redaction (input guardrail for resumes).

Resumes are redacted *before* any text is sent to a model, so contact details never
reach the API provider, the cache, or the logs. Patterns come from M13 Lab 1, with
the fixes found there: phones in parentheses, and Luhn-validated card numbers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


# Ordered: specific patterns first so broad ones can't consume their characters.
PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "url": re.compile(r"\b(?:https?://|www\.)\S+|\b(?:linkedin\.com|github\.com)/\S+", re.I),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)"),
    "phone": re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "street_address": re.compile(
        r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|Terrace|Ter|Circle|Cir|Parkway|Pkwy)\b\.?"
    ),
}
VALIDATORS = {"credit_card": luhn_ok}


@dataclass
class RedactionResult:
    text: str
    found: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.found.values())


def _matches(kind: str, pattern: re.Pattern, text: str) -> list[re.Match]:
    check = VALIDATORS.get(kind, lambda s: True)
    return [m for m in pattern.finditer(text) if check(m.group(0))]


def redact(text: str, *, redact_name_line: bool = True) -> RedactionResult:
    """Replace PII with labeled placeholders. Optionally treat the first line as the name."""
    found: dict[str, int] = {}
    if redact_name_line:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.strip():
                # A resume's first non-empty line is almost always the candidate's name.
                if len(line.split()) <= 5 and not any(ch.isdigit() for ch in line):
                    lines[i] = "[REDACTED:NAME]"
                    found["name"] = 1
                break
        text = "\n".join(lines)

    for kind, pattern in PII_PATTERNS.items():
        ms = _matches(kind, pattern, text)
        if ms:
            found[kind] = found.get(kind, 0) + len(ms)
            for m in reversed(ms):
                text = text[: m.start()] + f"[REDACTED:{kind.upper()}]" + text[m.end() :]
    return RedactionResult(text=text, found=found)


def find_pii(text: str) -> dict[str, list[str]]:
    """Detect (without redacting) - used by the output guardrail."""
    return {k: [m.group(0) for m in ms] for k, p in PII_PATTERNS.items() if (ms := _matches(k, p, text))}
