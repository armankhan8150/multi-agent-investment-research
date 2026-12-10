import pytest

from report_pdf import build_pdf


def test_build_pdf_returns_a_pdf_for_a_markdown_report():
    pdf = build_pdf(
        "# Investment Summary\n\nRevenue grew 12%.\n\n"
        "RECOMMENDATION: HOLD | RISK GRADE: MODERATE | MOAT: WEAK",
        "Example Corp",
    )

    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 500


def test_build_pdf_rejects_empty_report():
    with pytest.raises(ValueError, match="report_text is empty"):
        build_pdf("  ", "Example Corp")
