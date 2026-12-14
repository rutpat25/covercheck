"""Safety checks on what the user types, BEFORE anything is sent to an AI model.

CoverCheck never needs to know who the patient is. The question is about a
service and a clinical situation ("CPAP, AHI of 22, daytime sleepiness").
So if someone pastes something that looks like a patient identifier, we stop
and ask them to remove it. That keeps protected health information (PHI) out
of a free AI API, whose free tier may use inputs to improve its models.

These patterns follow HIPAA's "Safe Harbor" list of identifiers (names,
dates, phone numbers, emails, SSNs, record numbers, addresses, ...). They are
a safety net, not a guarantee, which is why the app also tells users not to
enter identifiers in the first place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_QUESTION_CHARS = 1200

# Medicare Beneficiary Identifier: 11 characters, letters exclude S, L, O, I, B, Z.
_L = "[AC-HJKMNP-RT-Y]"
_A = "[AC-HJKMNP-RT-Y0-9]"
MBI = rf"\b[1-9]{_L}{_A}\d-?{_L}{_A}\d-?{_L}{_L}\d\d\b"

PATTERNS: dict[str, re.Pattern] = {
    "Social Security number": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "Medicare ID (MBI)": re.compile(MBI, re.IGNORECASE),
    "phone number": re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"),
    "email address": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "full date (e.g. date of birth)": re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}\b"),
    "medical record number": re.compile(
        r"\b(?:MRN|medical record(?: number)?|chart(?: number)?)\s*(?:#|no\.?|number)?\s*:?\s*[A-Z0-9-]{4,}",
        re.IGNORECASE,
    ),
    "patient name": re.compile(
        r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][a-z]+|\b(?:patient(?:'s)? name|name is)\s*:?\s*[A-Z][a-z]+"
    ),
    "street address": re.compile(
        r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct)\b"
    ),
}


@dataclass
class GuardResult:
    ok: bool
    problems: list[str]

    @property
    def message(self) -> str:
        if self.ok:
            return ""
        return (
            "Please remove patient identifiers before asking. I found what looks like: "
            + ", ".join(self.problems)
            + ". Describe the situation without them (for example: '67-year-old, AHI of 22, daytime sleepiness')."
        )


def check_question(text: str) -> GuardResult:
    text = text or ""
    if not text.strip():
        return GuardResult(False, ["an empty question"])
    if len(text) > MAX_QUESTION_CHARS:
        return GuardResult(False, [f"a question longer than {MAX_QUESTION_CHARS} characters"])
    found = [label for label, pattern in PATTERNS.items() if pattern.search(text)]
    return GuardResult(not found, found)
