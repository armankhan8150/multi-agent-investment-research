"""
Custom Tools for the Investment Due Diligence Multi-Agent System
================================================================
4 custom tools:
  1. financial_calculator   – Computes ratios/metrics from financial figures
  2. risk_scorer            – Generates a structured risk assessment with scores
  3. competitor_matrix      – Builds a structured competitor comparison table
  4. report_formatter       – Formats and saves the final investment report to disk
"""

import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from crewai.tools import tool

# ── Shared output directory ───────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = _ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM TOOL 1 — Financial Metrics Calculator
# ══════════════════════════════════════════════════════════════════════════════
@tool("Financial Metrics Calculator")
def financial_calculator(input_data: str) -> str:
    """
    Calculate key financial ratios and metrics from provided financial data.

    HOW TO USE:
    Provide financial figures in natural language or key-value format, e.g.:
    'revenue: 50000000, net_income: 7500000, total_assets: 120000000,
     total_debt: 30000000, equity: 90000000, price: 45.50, eps: 3.20'
    Units such as '383.3 billion', '7.5M' or '500K' are also understood.

    Computes: Net Profit Margin, Gross Margin, ROE, ROA, Debt-to-Equity,
    Current Ratio, P/E Ratio, Debt/EBITDA,     No industry benchmarks or recommendations are inferred.

    Returns a structured financial health report.
    """
    text = input_data.lower()

    # A number with optional thousands separators, decimals and a unit suffix
    NUM = r"\$?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(billion|million|thousand|bn|b|m|k)?\b"

    patterns = {
        "revenue":             rf"revenue[:\s=]+{NUM}",
        "net_income":          rf"net[\s_]?income[:\s=]+{NUM}",
        "gross_profit":        rf"gross[\s_]?profit[:\s=]+{NUM}",
        "total_assets":        rf"total[\s_]?assets[:\s=]+{NUM}",
        "total_debt":          rf"total[\s_]?debt[:\s=]+{NUM}",
        # "equity" also occurs inside ratio names -- "Return on Equity: 21.43%",
        # "Debt-to-Equity: 0.36x", "Debt/Equity: 0.36" -- where the number that
        # follows is a ratio, not a balance-sheet figure. Without these guards
        # the old pattern set equity=21.43 from an ROE line, silently corrupting
        # every ROE and Debt/Equity result computed below.
        #   (?<![-/\w]) rejects "...-equity", ".../equity"
        #   (?<!on\s)   rejects "return on equity"
        #   (?<!to\s)   rejects "debt to equity"
        "equity":              rf"(?<![-/\w])(?<!on\s)(?<!to\s)"
                               rf"(?:total[\s_]+|shareholders?'?s?[\s_]+|stockholders?'?s?[\s_]+)?"
                               rf"equity[:\s=]+{NUM}",
        "current_assets":      rf"current[\s_]?assets[:\s=]+{NUM}",
        "current_liabilities": rf"current[\s_]?liabilities[:\s=]+{NUM}",
        "price":               rf"(?:stock[\s_]?)?price[:\s=]+{NUM}",
        "eps":                 rf"\beps[:\s=]+{NUM}",
        "ebitda":              rf"ebitda[:\s=]+{NUM}",
        "market_cap":          rf"market[\s_]?cap(?:italization)?[:\s=]+{NUM}",
    }

    def _parse_number(num: str, suffix: str | None) -> float:
        """Convert '1.5' + 'billion' / 'b' / 'bn' etc. to a float."""
        mult = {
            "b": 1e9, "bn": 1e9, "billion": 1e9,
            "m": 1e6, "million": 1e6,
            "k": 1e3, "thousand": 1e3,
        }
        return float(num.replace(",", "")) * mult.get((suffix or "").lower(), 1)

    # Fields that are absolute currency amounts rather than ratios or per-share
    # figures. A bare value under 1,000 with no magnitude suffix in one of these
    # is far more likely to be a stray ratio or percentage than a real figure,
    # so it is discarded instead of silently poisoning a calculation.
    amount_fields = {
        "revenue", "net_income", "gross_profit", "total_assets", "total_debt",
        "equity", "current_assets", "current_liabilities", "ebitda", "market_cap",
    }

    nums: dict[str, float] = {}
    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            try:
                value = _parse_number(m.group(1), m.group(2))
            except ValueError:
                continue
            if key in amount_fields and m.group(2) is None and value < 1000:
                continue
            nums[key] = value

    def has(*keys: str) -> bool:
        """True if every key was parsed out of the input.

        Presence only -- this does NOT check for non-zero denominators. Each
        caller below guards its own divisor (e.g. `and nums["revenue"] != 0`).
        """
        return all(k in nums for k in keys)

    lines = [
        "📊  FINANCIAL METRICS ANALYSIS REPORT",
        "=" * 52,
    ]

    calculated = False

    if has("revenue", "net_income") and nums["revenue"] != 0:
        margin = (nums["net_income"] / nums["revenue"]) * 100
        lines.append(f"Net Profit Margin       : {margin:>8.2f}%")
        calculated = True

    if has("revenue", "gross_profit") and nums["revenue"] != 0:
        gm = (nums["gross_profit"] / nums["revenue"]) * 100
        lines.append(f"Gross Profit Margin     : {gm:>8.2f}%")
        calculated = True

    if has("net_income", "equity") and nums["equity"] != 0:
        roe = (nums["net_income"] / nums["equity"]) * 100
        lines.append(f"Return on Equity (ROE)  : {roe:>8.2f}%")
        calculated = True

    if has("net_income", "total_assets") and nums["total_assets"] != 0:
        roa = (nums["net_income"] / nums["total_assets"]) * 100
        lines.append(f"Return on Assets (ROA)  : {roa:>8.2f}%")
        calculated = True

    if has("total_debt", "equity") and nums["equity"] != 0:
        d2e = nums["total_debt"] / nums["equity"]
        lines.append(f"Debt-to-Equity Ratio    : {d2e:>8.2f}x")
        calculated = True

    if has("current_assets", "current_liabilities") and nums["current_liabilities"] != 0:
        cr = nums["current_assets"] / nums["current_liabilities"]
        lines.append(f"Current Ratio           : {cr:>8.2f}x")
        calculated = True

    if has("price", "eps") and nums["eps"] > 0:
        pe = nums["price"] / nums["eps"]
        lines.append(f"P/E Ratio               : {pe:>8.2f}x")
        calculated = True

    if has("ebitda", "total_debt") and nums["ebitda"] != 0:
        leverage = nums["total_debt"] / nums["ebitda"]
        lines.append(f"Debt / EBITDA           : {leverage:>8.2f}x")
        calculated = True

    if not calculated:
        lines.append("⚠️  No specific financial figures found in input.")
        lines.append("   Provide figures like: 'revenue: 50M, net_income: 7.5M'")
        lines.append("")
        lines.append("📌 KEY RATIO FORMULAS:")
        lines.append("   • Net Profit Margin   = Net Income / Revenue × 100")
        lines.append("   • ROE                 = Net Income / Equity × 100")
        lines.append("   • ROA                 = Net Income / Total Assets × 100")
        lines.append("   • Debt-to-Equity      = Total Debt / Total Equity")
        lines.append("   • Current Ratio       = Current Assets / Current Liabilities")
        lines.append("   • P/E Ratio           = Stock Price / Earnings Per Share")

    lines.extend([
        "",
        "Calculated from supplied figures only; source values are not verified and "
        "no industry-adjusted benchmarks are applied.",
    ])
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM TOOL 2 — Risk Score Generator
# ══════════════════════════════════════════════════════════════════════════════
@tool("Risk Score Generator")
def risk_scorer(risk_factors: str) -> str:
    """
    Validate and summarize analyst-assigned risk scores from structured JSON.

    The input must contain market, financial, operational, regulatory, and
    competitive objects. Each object requires a 1-10 score, rationale, and
    evidence. The score is a qualitative analyst judgment, not a calibrated
    statistical model.
    """
    dimensions = {
        "market": "Market Risk",
        "financial": "Financial Risk",
        "operational": "Operational Risk",
        "regulatory": "Regulatory Risk",
        "competitive": "Competitive Risk",
    }

    try:
        payload = json.loads(risk_factors)
    except json.JSONDecodeError as exc:
        return (
            "Invalid risk assessment JSON. Provide all five dimensions as objects "
            "with score, rationale, evidence, and optional source_urls. "
            f"Parser detail: {exc.msg}"
        )
    if not isinstance(payload, dict):
        return "Invalid risk assessment: the JSON root must be an object."

    scores: list[float] = []
    lines = ["INVESTMENT RISK ASSESSMENT", "=" * 32]
    for key, label in dimensions.items():
        item = payload.get(key)
        if not isinstance(item, dict):
            return f"Invalid risk assessment: missing object for '{key}'."

        score = item.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 1 <= score <= 10:
            return f"Invalid risk assessment: '{key}.score' must be a number from 1 to 10."

        rationale = item.get("rationale")
        evidence = item.get("evidence")
        if not isinstance(rationale, str) or not rationale.strip():
            return f"Invalid risk assessment: '{key}.rationale' is required."
        if not isinstance(evidence, str) or not evidence.strip():
            return f"Invalid risk assessment: '{key}.evidence' is required."

        source_urls = item.get("source_urls", [])
        if not isinstance(source_urls, list) or not all(
            isinstance(url, str) and urlparse(url).scheme in {"http", "https"}
            and urlparse(url).netloc
            for url in source_urls
        ):
            return f"Invalid risk assessment: '{key}.source_urls' must be a list of HTTP(S) URLs."

        scores.append(float(score))
        lines.extend([
            "",
            f"{label}: {score:g}/10",
            f"Rationale: {rationale.strip()}",
            f"Evidence: {evidence.strip()}",
            "Sources: " + (", ".join(source_urls) if source_urls else "Not provided"),
        ])

    overall = sum(scores) / len(scores)
    if overall <= 3.5:
        grade = "LOW"
    elif overall <= 5.5:
        grade = "MODERATE"
    elif overall <= 7.5:
        grade = "HIGH"
    else:
        grade = "CRITICAL"

    lines.extend([
        "",
        f"Equal-weight average: {overall:.1f}/10",
        f"Overall Risk Grade: {grade}",
        "Interpretation: qualitative analyst judgment; not statistically calibrated.",
    ])
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM TOOL 3 — Competitor Comparison Matrix
# ══════════════════════════════════════════════════════════════════════════════
@tool("Competitor Comparison Matrix")
def competitor_matrix(input_data: str) -> str:
    """
    Render competitor facts supplied as JSON without inventing missing values.

    Required keys: company (name and optional metrics), competitors (1-5 objects
    with a name), and moat_assessment (summary and evidence). Metric fields are
    revenue, market_cap, growth, margins, and innovation. Each entity may
    include source_urls.
    """
    try:
        payload = json.loads(input_data)
    except json.JSONDecodeError as exc:
        return f"Invalid competitor JSON. Provide the documented structure. Parser detail: {exc.msg}"
    if not isinstance(payload, dict):
        return "Invalid competitor data: the JSON root must be an object."

    company = payload.get("company")
    competitors = payload.get("competitors")
    moat = payload.get("moat_assessment")
    if not isinstance(company, dict) or not isinstance(company.get("name"), str):
        return "Invalid competitor data: 'company' must contain a name."
    if not isinstance(competitors, list) or not 1 <= len(competitors) <= 5:
        return "Invalid competitor data: provide between one and five competitors."
    if not isinstance(moat, dict) or not isinstance(moat.get("summary"), str):
        return "Invalid competitor data: 'moat_assessment.summary' is required."
    if not isinstance(moat.get("evidence"), str) or not moat["evidence"].strip():
        return "Invalid competitor data: 'moat_assessment.evidence' is required."

    metrics = ("revenue", "market_cap", "growth", "margins", "innovation")
    headers = ("Company", "Revenue", "Market cap", "Growth", "Margins", "Innovation", "Sources")

    def cell(value: object) -> str:
        text = str(value).strip() if value is not None else ""
        return re.sub(r"[\r\n|]+", " / ", text) or "Not reported"

    def row(entity: dict) -> list[str] | None:
        name = entity.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        sources = entity.get("source_urls", [])
        if not isinstance(sources, list) or not all(
            isinstance(url, str) and urlparse(url).scheme in {"http", "https"}
            and urlparse(url).netloc
            for url in sources
        ):
            return None
        return [
            cell(name),
            *(cell(entity.get(metric)) for metric in metrics),
            cell(", ".join(sources) if sources else None),
        ]

    company_row = row(company)
    if company_row is None:
        return "Invalid competitor data: company needs a name and valid HTTP(S) source_urls."

    competitor_rows = []
    for entity in competitors:
        if not isinstance(entity, dict):
            return "Invalid competitor data: each competitor must be an object."
        values = row(entity)
        if values is None:
            return "Invalid competitor data: every entity needs a name and valid HTTP(S) source_urls."
        competitor_rows.append(values)

    moat_sources = moat.get("source_urls", [])
    if not isinstance(moat_sources, list) or not all(
        isinstance(url, str) and urlparse(url).scheme in {"http", "https"}
        and urlparse(url).netloc
        for url in moat_sources
    ):
        return "Invalid competitor data: moat_assessment.source_urls must contain HTTP(S) URLs."

    lines = [
        f"COMPETITOR COMPARISON: {cell(company['name'])}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for values in [company_row, *competitor_rows]:
        lines.append("| " + " | ".join(values) + " |")
    lines.extend([
        "",
        "MOAT ASSESSMENT",
        f"Summary: {cell(moat['summary'])}",
        f"Evidence: {cell(moat['evidence'])}",
        "Sources: " + cell(", ".join(moat_sources) or None),
        "Missing values are shown as Not reported; no data was inferred by this tool.",
    ])
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM TOOL 4 — Report Formatter & File Saver
# ══════════════════════════════════════════════════════════════════════════════
@tool("Investment Report Formatter")
def report_formatter(report_content: str, company: str) -> str:
    """
    Format and save the final consolidated investment due diligence report to disk.

    HOW TO USE:
    Provide the complete report content and the target company name. This tool will:
    1. Add a professional header with timestamp
    2. Add a disclaimer footer
    3. Save the report to the output/ directory as a .txt file
    4. Return the file path and a formatted preview

    Not attached to any agent: crew.py calls this directly after kickoff()
    returns, because the hierarchical manager has no tools.
    """
    if not isinstance(report_content, str) or not report_content.strip():
        raise ValueError("report_content must not be empty")
    if not isinstance(company, str) or not company.strip():
        raise ValueError("company must not be empty")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    date_tag  = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    company_slug = re.sub(r"[^a-z0-9]+", "-", company.casefold()).strip("-")[:48]
    filename = f"investment_report_{company_slug or 'company'}_{date_tag}.txt"
    filepath = OUTPUT_DIR / filename

    # Professional report wrapper
    full_report = f"""
{'=' * 70}
        INVESTMENT DUE DILIGENCE REPORT
        AI Multi-Agent Research System | CrewAI + Gemini
        Generated: {timestamp}
{'=' * 70}

{report_content}

{'─' * 70}
DISCLAIMER: This report is generated by an AI multi-agent system for
informational and educational purposes only. It does not constitute
financial advice. Past performance does not guarantee future results.
Always consult a qualified financial advisor before making investment
decisions.
{'─' * 70}
Report File: {filepath}
{'=' * 70}
"""

    try:
        with filepath.open("x", encoding="utf-8") as f:
            f.write(full_report)
    except OSError as exc:
        raise OSError(f"Could not save investment report to {filepath}: {exc}") from exc

    preview_lines = full_report.split("\n")[:30]
    preview = "\n".join(preview_lines) + "\n... [report continues] ..."

    return f"✅ Report saved to: {filepath}\n\n{preview}"