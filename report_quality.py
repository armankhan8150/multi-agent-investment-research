"""Deterministic checks for report citations and its machine-readable verdict line."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

_URL_RE = re.compile(r"https?://[^\s<>\])}]+", re.IGNORECASE)
_SUMMARY_RE = re.compile(
    r"RECOMMENDATION:\s*(BUY|HOLD|AVOID)\s*\|\s*"
    r"RISK GRADE:\s*(LOW|MODERATE|HIGH|CRITICAL)\s*\|\s*"
    r"MOAT:\s*(STRONG|MODERATE|WEAK|NONE)",
    re.IGNORECASE,
)
_AUDIT_STATUS_RE = re.compile(r"\b(SUPPORTED|CONTRADICTED|UNVERIFIED)\b", re.IGNORECASE)
_AUDIT_SECTION_RE = re.compile(r"\bSOURCE EVIDENCE REVIEW\b", re.IGNORECASE)


def _extract_urls(text: str) -> set[str]:
    urls = set()
    for match in _URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;:!?")
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            urls.add(url)
    return urls


def check_report_quality(
    final_report: str,
    research_reports: list[str],
    source_audit: str | None = None,
) -> dict:
    """Check that final citations were cited by workers and the verdict line is valid.

    This function checks link consistency and verdict format only. Page retrieval
    and model-assisted claim comparison happen in a separate crew task.
    """
    research_urls = set().union(*(_extract_urls(report) for report in research_reports))
    final_urls = _extract_urls(final_report)
    unmatched_urls = sorted(final_urls - research_urls)
    final_lines = [
        line.strip().strip("*").strip()
        for line in final_report.splitlines()
        if line.strip()
    ]
    summary_present = bool(final_lines and _SUMMARY_RE.fullmatch(final_lines[-1]))
    audit_present = (
        source_audit is not None
        and "source evidence audit" in source_audit.lower()
        and bool(_AUDIT_STATUS_RE.search(source_audit))
    )
    audit_section_present = bool(_AUDIT_SECTION_RE.search(final_report))

    issues = []
    if not research_urls:
        issues.append("No source URLs were found in the specialist reports.")
    if not final_urls:
        issues.append("The final report contains no source URLs.")
    if unmatched_urls:
        issues.append("The final report cites URLs absent from specialist reports.")
    if not summary_present:
        issues.append("The final line does not match the required recommendation summary.")
    if source_audit is not None and not audit_present:
        issues.append("The source evidence audit is missing or lacks claim-verdict labels.")
    if source_audit is not None and not audit_section_present:
        issues.append("The final report is missing its Source Evidence Review section.")

    return {
        "status": "PASS" if not issues else "REVIEW",
        "research_source_count": len(research_urls),
        "final_source_count": len(final_urls),
        "unmatched_final_sources": unmatched_urls,
        "summary_line_valid": summary_present,
        "source_audit_present": audit_present if source_audit is not None else None,
        "source_evidence_review_present": (
            audit_section_present if source_audit is not None else None
        ),
        "issues": issues,
        "scope": (
            "These deterministic checks cover link consistency and verdict format only. "
            "See the separate model-assisted source evidence audit for extracted-page "
            "comparisons; source contents and factual truth are not independently verified."
        ),
    }
