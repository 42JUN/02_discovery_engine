"""Strip personal details before anything is stored or sent to a model."""
import re

PATTERNS = [
    (re.compile(r"(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}"), "[phone]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"\b[A-Z]{2,5}\d{8,}\b"), "[invoice]"),
    (re.compile(r"\b\d{6}\b"), "[pincode]"),
    (re.compile(r"\b(?:flat|house|plot|door)\s*(?:no\.?|number)?\s*[\w/-]+", re.I), "[address]"),
]


def scrub(text: str) -> str:
    if not isinstance(text, str):
        return text
    for pat, repl in PATTERNS:
        text = pat.sub(repl, text)
    return text
