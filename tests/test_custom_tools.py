"""Unit tests for the custom tools in tools/custom_tools.py.

Run from the project root:

    pip install pytest
    pytest -v

The tools are CrewAI @tool objects, so they are invoked through .run(**kwargs)
rather than called directly -- the same way crew.py invokes report_formatter.
"""

import re
import sys
from pathlib import Path

import pytest

# Make the project root importable when pytest is run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.custom_tools import (  # noqa: E402
    competitor_matrix,
    financial_calculator,
    report_formatter,
    risk_scorer,
)


def calc(text: str) -> str:
    return financial_calculator.run(input_data=text)


def value_of(output: str, label: str) -> float:
    """Pull the numeric value of a labelled metric line out of the report."""
    m = re.search(rf"{re.escape(label)}\s*:\s*([\d.]+)", output)
    assert m, f"{label!r} not found in:\n{output}"
    return float(m.group(1))


def has_metric(output: str, label: str) -> bool:
    """True if `label` was actually computed.

    Checks for the 'Label : <number>' form specifically -- the fallback help
    text lists the same labels with '=' in the formula lines, so a plain
    substring check would match those too.
    """
    return bool(re.search(rf"{re.escape(label)}\s*:\s*[\d.]", output))


# ══════════════════════════════════════════════════════════════════════════════
#  financial_calculator -- regression tests for the equity parsing bug
# ══════════════════════════════════════════════════════════════════════════════

class TestEquityParsing:
    """The 'equity' pattern used to match inside ratio names.

    'Return on Equity: 21.43%' set equity=21.43, which then silently produced
    a wrong ROE and Debt-to-Equity from a number that was never a balance-sheet
    figure. These tests pin that behaviour shut.
    """

    @pytest.mark.parametrize("ratio_text", [
        "return on equity: 21.43%",
        "debt-to-equity: 0.36x",
        "debt-to-equity ratio: 0.36",
        "debt to equity = 1.2",
        "total debt/equity: 0.36",
    ])
    def test_ratio_names_are_not_read_as_equity(self, ratio_text):
        # net_income is present so ROE would be computed if equity were parsed.
        out = calc(f"net_income: 7500000, {ratio_text}")
        assert not has_metric(out, "Return on Equity (ROE)")
        assert not has_metric(out, "Debt-to-Equity Ratio")

    @pytest.mark.parametrize("equity_text,expected", [
        ("equity: 90000000",                  90_000_000),
        ("total equity: 70 million",          70_000_000),
        ("shareholders equity: 70.0 million", 70_000_000),
        ("shareholders' equity: $70.0 million", 70_000_000),
        ("stockholders equity: 70 m",         70_000_000),
    ])
    def test_real_equity_figures_still_parse(self, equity_text, expected):
        out = calc(f"net_income: 15000000, {equity_text}")
        roe = value_of(out, "Return on Equity (ROE)")
        assert roe == pytest.approx(15_000_000 / expected * 100, rel=1e-3)

    def test_roe_line_does_not_poison_a_real_equity_figure(self):
        """Both an ROE mention and a real equity figure in the same input."""
        out = calc(
            "net_income: 15000000, total equity: 70 million, "
            "return on equity: 21.43%"
        )
        assert value_of(out, "Return on Equity (ROE)") == pytest.approx(21.43, rel=1e-2)


class TestMagnitudeGuard:
    """Bare sub-1000 values in absolute-amount fields are discarded."""

    def test_small_bare_amount_is_rejected(self):
        out = calc("revenue: 0.36, net_income: 0.1")
        assert "No specific financial figures found" in out

    def test_small_value_with_a_suffix_is_kept(self):
        out = calc("revenue: 500 million, net_income: 50 million")
        assert value_of(out, "Net Profit Margin") == pytest.approx(10.0, rel=1e-3)

    def test_per_share_fields_are_not_subject_to_the_guard(self):
        out = calc("price: 45.50, eps: 3.20")
        assert value_of(out, "P/E Ratio") == pytest.approx(45.50 / 3.20, rel=1e-3)


class TestRatioMath:
    """The arithmetic itself, against hand-computed values."""

    def test_net_profit_margin(self):
        out = calc("revenue: 50000000, net_income: 7500000")
        assert value_of(out, "Net Profit Margin") == pytest.approx(15.0, rel=1e-3)

    def test_debt_to_equity(self):
        out = calc("total_debt: 30000000, equity: 90000000")
        assert value_of(out, "Debt-to-Equity Ratio") == pytest.approx(0.3333, rel=1e-2)

    def test_current_ratio(self):
        out = calc("current_assets: 20000000, current_liabilities: 10000000")
        assert value_of(out, "Current Ratio") == pytest.approx(2.0, rel=1e-3)

    def test_unit_suffixes(self):
        """'383.3 billion' and '7.5M' style inputs scale correctly."""
        out = calc("revenue: 383.3 billion, net_income: 97 billion")
        assert value_of(out, "Net Profit Margin") == pytest.approx(25.31, rel=1e-2)

    def test_zero_denominator_is_skipped_not_crashed(self):
        # "0 million" carries a suffix, so it survives the magnitude guard and
        # reaches the divide-by-zero check, which is what this test targets.
        out = calc("revenue: 0 million, net_income: 7500000")
        assert not has_metric(out, "Net Profit Margin")

    def test_no_figures_returns_formula_help(self):
        out = calc("Apple is a large technology company.")
        assert "No specific financial figures found" in out
        assert "KEY RATIO FORMULAS" in out


# ══════════════════════════════════════════════════════════════════════════════
#  risk_scorer
# ══════════════════════════════════════════════════════════════════════════════

class TestRiskScorer:
    def _payload(self, score=5):
        import json
        return json.dumps({
            dimension: {
                "score": score,
                "rationale": f"Rationale for {dimension}",
                "evidence": f"Evidence for {dimension}",
                "source_urls": ["https://example.com/source"],
            }
            for dimension in ("market", "financial", "operational", "regulatory", "competitive")
        })

    def test_reports_analyst_scores_and_evidence(self):
        out = risk_scorer.run(risk_factors=self._payload(score=8))
        assert "8/10" in out
        assert "CRITICAL" in out
        assert "Evidence for market" in out
        assert "https://example.com/source" in out
        assert "not statistically calibrated" in out

    def test_keywords_do_not_change_supplied_scores(self):
        payload = self._payload(score=2).replace(
            "Evidence for market",
            "Severe debt, litigation, recession, supply-chain and default risks",
        )
        out = risk_scorer.run(risk_factors=payload)

        assert "Market Risk: 2/10" in out

    def test_rejects_missing_dimensions_and_invalid_scores(self):
        assert "missing object for 'market'" in risk_scorer.run(risk_factors="{}")
        payload = self._payload()
        payload = payload.replace('"score": 5', '"score": 11', 1)
        assert "must be a number from 1 to 10" in risk_scorer.run(risk_factors=payload)

    def test_all_five_dimensions_are_reported(self):
        out = risk_scorer.run(risk_factors=self._payload())
        for dim in ["Market Risk", "Financial Risk", "Operational Risk",
                    "Regulatory Risk", "Competitive Risk"]:
            assert dim in out


# ══════════════════════════════════════════════════════════════════════════════
#  competitor_matrix
# ══════════════════════════════════════════════════════════════════════════════

class TestCompetitorMatrix:
    def _payload(self):
        import json
        return json.dumps({
            "company": {
                "name": "Tesla",
                "revenue": "$97B (FY2024)",
                "source_urls": ["https://example.com/tesla"],
            },
            "competitors": [
                {
                    "name": "Ford",
                    "revenue": "$185B (FY2024)",
                    "growth": "Not reported",
                    "source_urls": ["https://example.com/ford"],
                }
            ],
            "moat_assessment": {
                "summary": "Moderate, based on the stated evidence",
                "evidence": "Brand and charging network",
                "source_urls": ["https://example.com/moat"],
            },
        })

    def test_renders_supplied_facts_and_citations(self):
        out = competitor_matrix.run(input_data=self._payload())
        assert "Tesla" in out and "Ford" in out
        assert "$97B (FY2024)" in out
        assert "https://example.com/ford" in out
        assert "Moderate, based on the stated evidence" in out
        assert "Not reported" in out

    def test_rejects_unstructured_input_instead_of_guessing(self):
        out = competitor_matrix.run(input_data="Tesla competes with Ford")
        assert "Invalid competitor JSON" in out
        assert "[Collect]" not in out


# ══════════════════════════════════════════════════════════════════════════════
#  report_formatter
# ══════════════════════════════════════════════════════════════════════════════

class TestReportFormatter:
    def test_writes_a_file_and_reports_the_path(self, tmp_path, monkeypatch):
        import tools.custom_tools as ct
        monkeypatch.setattr(ct, "OUTPUT_DIR", tmp_path)

        out = report_formatter.run(
            report_content="RECOMMENDATION: BUY",
            company="Tesla, Inc.",
        )
        assert "Report saved to" in out

        written = list(tmp_path.glob("investment_report_tesla-inc_*.txt"))
        assert len(written) == 1
        body = written[0].read_text(encoding="utf-8")
        assert "RECOMMENDATION: BUY" in body
        assert "DISCLAIMER" in body

    def test_save_failure_is_raised(self, tmp_path, monkeypatch):
        import tools.custom_tools as ct
        monkeypatch.setattr(ct, "OUTPUT_DIR", tmp_path / "missing")

        with pytest.raises(OSError, match="Could not save investment report"):
            report_formatter.run(
                report_content="RECOMMENDATION: HOLD",
                company="Example",
            )

    def test_company_text_cannot_escape_output_directory(self, tmp_path, monkeypatch):
        import tools.custom_tools as ct
        monkeypatch.setattr(ct, "OUTPUT_DIR", tmp_path)

        report_formatter.run(
            report_content="RECOMMENDATION: HOLD",
            company="../../outside",
        )

        assert list(tmp_path.glob("investment_report_outside_*.txt"))
