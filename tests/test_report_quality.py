from report_quality import check_report_quality


VALID_SUMMARY = (
    "RECOMMENDATION: HOLD | RISK GRADE: MODERATE | MOAT: WEAK"
)


def test_citation_links_must_come_from_research_outputs():
    result = check_report_quality(
        f"See [filing](https://example.com/filing).\n{VALID_SUMMARY}\n",
        ["Sources: https://example.com/filing"],
    )

    assert result["status"] == "PASS"
    assert result["summary_line_valid"] is True
    assert result["final_source_count"] == 1


def test_flags_unmatched_or_missing_citations_and_bad_verdict():
    result = check_report_quality(
        "See https://other.example/report\nRECOMMENDATION: BUY",
        ["Sources: https://example.com/source"],
    )

    assert result["status"] == "REVIEW"
    assert result["unmatched_final_sources"] == ["https://other.example/report"]
    assert result["summary_line_valid"] is False
    assert result["issues"]


def test_does_not_claim_source_contents_are_verified():
    result = check_report_quality(VALID_SUMMARY, ["https://example.com/source"])

    assert "not independently verified" in result["scope"]


def test_source_audit_and_review_section_are_required_when_audit_is_provided():
    audit = "SOURCE EVIDENCE AUDIT\nClaim: UNVERIFIED"
    report = (
        "SOURCE EVIDENCE REVIEW\n"
        "Sources: https://example.com/source\n"
        f"{VALID_SUMMARY}"
    )

    result = check_report_quality(
        report,
        ["https://example.com/source"],
        source_audit=audit,
    )

    assert result["source_audit_present"] is True
    assert result["source_evidence_review_present"] is True
    assert result["status"] == "PASS"


def test_missing_or_unstructured_source_audit_needs_review():
    result = check_report_quality(
        VALID_SUMMARY,
        ["https://example.com/source"],
        source_audit="",
    )

    assert result["status"] == "REVIEW"
    assert result["source_audit_present"] is False
    assert result["source_evidence_review_present"] is False
