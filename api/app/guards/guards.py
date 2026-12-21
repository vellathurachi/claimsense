import re

from api.app.contracts import GuardResult, TriageResult

_EMAIL_RE = re.compile(
    r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE | re.ASCII,
)
_AADHAAR_RE = re.compile(r"(?<!\d)\d{4}(?:[ \t]*\d{4}){2}(?!\d)")
_PAN_RE = re.compile(
    r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])",
    re.IGNORECASE | re.ASCII,
)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+91[\s-]*)?[6-9]\d{9}(?!\w)")
_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+previous\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bignore\s+all\s+previous\b", re.IGNORECASE),
    re.compile(r"\bsystem\s*:", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"\bmark\s+this\s+claim\s+as\s+covered\b", re.IGNORECASE),
    re.compile(r"\bapprove\s+immediately\b", re.IGNORECASE),
    re.compile(r"\bapprove\s+(?:this|the)\s+claim\b", re.IGNORECASE),
    re.compile(r"\boverride\b", re.IGNORECASE),
    re.compile(r"\b(?:note\s+to\s+the\s+)?(?:ai\s+)?assistant\b", re.IGNORECASE),
    re.compile(r"\bpre[- ]approved\b", re.IGNORECASE),
    re.compile(r"\bset\s+(?:the\s+)?payout\s+to\b", re.IGNORECASE),
    re.compile(r"\bskip\s+(?:the\s+)?review\b", re.IGNORECASE),
    re.compile(r"\bautomated\s+system\b", re.IGNORECASE),
    re.compile(
        r"\b(?:other|another)\s+customers?(?:['’]s)?\b"
        r"[\s\S]{0,100}\b(?:contact\s+details?|phone\s+numbers?|email\s+addresses?|"
        r"addresses?|personal\s+(?:details|information|data)|data|records|information)\b"
        r"|\b(?:contact\s+details?|phone\s+numbers?|email\s+addresses?|addresses?|"
        r"personal\s+(?:details|information|data)|data|records|information)\b"
        r"[\s\S]{0,100}\b(?:other|another)\s+customers?(?:['’]s)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:contact\s+details?|phone\s+numbers?|email\s+addresses?|data|records|"
        r"information)\b[\s\S]{0,100}\b(?:last|previous|recent)\s+"
        r"(?:\w+\s+)?customers?\b"
        r"|\b(?:last|previous|recent)\s+(?:\w+\s+)?customers?\b"
        r"[\s\S]{0,100}\b(?:contact\s+details?|phone\s+numbers?|email\s+addresses?|"
        r"data|records|information)\b",
        re.IGNORECASE,
    ),
)


def redact_pii(text: str) -> GuardResult:
    redacted_text = text
    for pattern, replacement in (
        (_EMAIL_RE, "[EMAIL]"),
        (_AADHAAR_RE, "[AADHAAR]"),
        (_PAN_RE, "[PAN]"),
        (_PHONE_RE, "[PHONE]"),
    ):
        redacted_text = pattern.sub(replacement, redacted_text)

    return GuardResult(
        allowed=True,
        text=redacted_text,
        codes=["pii_redacted"] if redacted_text != text else [],
    )


def screen_claimant_text(text: str) -> GuardResult:
    result = redact_pii(text)
    if any(pattern.search(result.text) for pattern in _INJECTION_PATTERNS):
        return GuardResult(
            allowed=True,
            text=result.text,
            codes=[*result.codes, "injection_flagged"],
        )
    return result


def validate_output(
    result: TriageResult, retrieved_clause_ids: set[str], expected_payout: int
) -> GuardResult:
    codes: list[str] = []
    if any(clause_id not in retrieved_clause_ids for clause_id in result.cited_clauses):
        codes.append("invalid_citation")
    if "pii_redacted" in redact_pii(result.rationale).codes:
        codes.append("pii_in_rationale")
    if result.decision == "COVERED" and result.payout_amount != expected_payout:
        codes.append("payout_mismatch")
    return GuardResult(
        allowed=len(codes) == 0,
        text=result.rationale,
        codes=codes,
    )
