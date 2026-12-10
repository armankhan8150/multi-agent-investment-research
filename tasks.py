"""
Task Definitions for the Investment Due Diligence Multi-Agent System
=====================================================================
7 tasks — four specialist research tasks, manager drafting, source auditing, and review.

Task flow (specialist tasks are pre-assigned via `agent=`; manager handles draft/review):
  1. market_research_task       → Market Intelligence Analyst
  2. financial_analysis_task    → Financial Data Analyst
  3. risk_assessment_task       → Risk Assessment Specialist
  4. competitive_analysis_task  → Competitive Intelligence Analyst
  5. draft_report_task          → Investment Research Director (manager)
     ↑ context = outputs from tasks 1-4
  6. source_evidence_task       → Source Evidence Auditor
     ↑ context = outputs from tasks 1-4 and the draft
  7. final_review_task          → Investment Research Director (manager)
     ↑ context = outputs from tasks 1-6
"""

from crewai import Task

from agents import (
    create_competitive_analyst,
    create_financial_analyst,
    create_manager_agent,
    create_market_analyst,
    create_risk_analyst,
    create_source_auditor,
)


def create_tasks(company: str):
    """
    Instantiate all agents and tasks for a given target company.

    Returns a 3-tuple:
        (all_tasks, manager_agent, worker_agents)
    where all_tasks is [market, financial, risk, competitive, draft, audit, review] and
    worker_agents includes the 4 researchers and source auditor. The manager is
    returned separately because Crew() takes it via `manager_agent=`, not in
    `agents=`.
    """

    # Instantiate agents
    manager          = create_manager_agent()
    market_analyst   = create_market_analyst()
    financial_analyst = create_financial_analyst()
    risk_analyst     = create_risk_analyst()
    competitive_analyst = create_competitive_analyst()
    source_auditor = create_source_auditor()

    # ── TASK 1: Market Research ───────────────────────────────────────────────
    market_task = Task(
        description=(
            f"Conduct comprehensive market intelligence research on {company}.\n\n"
            "IDENTITY CHECK: Establish the company's official name, ticker (if public), "
            "exchange/jurisdiction, and official website before analyzing it. If the name "
            "matches multiple plausible entities, say so prominently and do not silently "
            "choose one.\n\n"
            "Your research must cover:\n"
            f"1. COMPANY OVERVIEW: What does {company} do? Business model, revenue streams, "
            "   key products/services, geographic presence, and customer segments.\n"
            f"2. INDUSTRY ANALYSIS: Total addressable market (TAM) size and growth rate. "
            "   Key industry drivers and headwinds. Where is the industry in its lifecycle?\n"
            f"3. RECENT NEWS: Last 6–12 months of significant news about {company} — "
            "   earnings surprises, product launches, executive changes, partnerships, M&A.\n"
            "4. MACRO FACTORS: Interest rates, inflation, consumer spending, regulatory "
            "   environment, and geopolitical factors affecting this industry.\n"
            "5. GROWTH CATALYSTS: What 3–5 specific factors could drive {company}'s growth "
            "   over the next 3–5 years?\n\n"
            f"Use web search and website scraping to gather current, factual information "
            f"about {company}. Cite a source URL and publication/as-of date for every "
            "material numeric or time-sensitive claim. End with a Sources list containing "
            "the exact URLs returned by research; do not invent URLs."
        ),
        expected_output=(
            f"A structured Market Intelligence Report for {company} with 6 clearly labeled "
            "sections: Company Identity (official name/ticker/jurisdiction), Company Overview, "
            "Industry Analysis, Recent News Highlights, "
            "Macro Environment, and Growth Catalysts. Each section should be 150–250 words "
            "with specific data points and citations. Include a 2–3 sentence Market Outlook "
            "summary and a Sources list at the end."
        ),
        agent=market_analyst,
    )

    # ── TASK 2: Financial Analysis ────────────────────────────────────────────
    financial_task = Task(
        description=(
            f"Perform a thorough financial analysis of {company}.\n\n"
            "Prefer primary sources: company annual/quarterly filings, earnings releases, "
            "and investor-relations material. For every financial figure, state currency, "
            "period/end date, and source URL. Distinguish reported data from estimates. "
            "If a figure cannot be sourced, say 'Not found' instead of guessing.\n\n"
            "Your analysis must cover:\n"
            f"1. REVENUE & GROWTH: Latest annual and quarterly revenue. YoY growth rate. "
            "   Revenue trend over the last 3 years.\n"
            f"2. PROFITABILITY: Gross margin, operating margin, net margin. EBITDA. "
            "   Are margins expanding or contracting?\n"
            f"3. BALANCE SHEET: Total assets, total debt, equity, cash & equivalents. "
            "   Debt-to-equity ratio. Is the balance sheet healthy?\n"
            f"4. CASH FLOW: Free cash flow (FCF). Is the company cash-flow positive? "
            "   FCF conversion rate from net income.\n"
            f"5. VALUATION: Current P/E ratio, P/S ratio, EV/EBITDA. "
            "   How does valuation compare to industry peers?\n"
            "6. FINANCIAL RATIOS: Use the Financial Metrics Calculator tool to compute "
            "   ROE, ROA, Current Ratio, and Debt/EBITDA from the figures you find.\n\n"
            f"Search for {company}'s latest filings and financial data. Use secondary sources "
            "only when primary data is unavailable, and label that limitation."
        ),
        expected_output=(
            f"A Financial Analysis Report for {company} with 6 sections: Revenue & Growth, "
            "Profitability, Balance Sheet Health, Cash Flow Analysis, Valuation Assessment, "
            "and Key Financial Ratios. Include sourced figures where available and mark "
            "unavailable figures 'Not found' rather than guessing. End with a Financial "
            "Health Rating: STRONG / ADEQUATE / WEAK and a 3-sentence explanation, followed "
            "by a Sources list of exact URLs."
        ),
        agent=financial_analyst,
    )

    # ── TASK 3: Risk Assessment ───────────────────────────────────────────────
    risk_task = Task(
        description=(
            f"Identify and score all material investment risks for {company}.\n\n"
            "Your assessment must address all 5 risk dimensions:\n"
            f"1. MARKET RISK: Industry cyclicality, economic sensitivity, demand volatility, "
            "   interest rate exposure, currency risk (if international).\n"
            f"2. FINANCIAL RISK: Leverage levels, debt maturity schedule, liquidity risk, "
            "   credit quality, any covenant risks, working capital issues.\n"
            f"3. OPERATIONAL RISK: Supply chain dependencies, key-person risks, technology "
            "   obsolescence, execution on strategy, product recalls or quality issues.\n"
            f"4. REGULATORY RISK: Ongoing litigation, antitrust exposure, environmental "
            "   regulations, data privacy risks, government policy changes.\n"
            f"5. COMPETITIVE RISK: Threat from disruption, loss of market share, pricing "
            "   pressure, substitute products, entry of well-funded competitors.\n\n"
            "For each dimension, assign a qualitative 1-10 score with a short rationale, "
            "specific evidence, and source URLs. Do not assign a low score just because "
            "evidence is missing. Pass the Risk Score Generator valid JSON in this shape:\n"
            '{"market":{"score":5,"rationale":"...","evidence":"...","source_urls":["https://..."]},'
            '"financial":{"score":5,"rationale":"...","evidence":"...","source_urls":["https://..."]},'
            '"operational":{"score":5,"rationale":"...","evidence":"...","source_urls":["https://..."]},'
            '"regulatory":{"score":5,"rationale":"...","evidence":"...","source_urls":["https://..."]},'
            '"competitive":{"score":5,"rationale":"...","evidence":"...","source_urls":["https://..."]}}\n'
            "Also identify 3 early-warning signals with measurable triggers and source URLs."
        ),
        expected_output=(
            f"A Risk Assessment Report for {company} containing: (a) Detailed findings for "
            "all 5 risk dimensions with specific evidence, (b) The Risk Score Generator output "
            "with numeric scores for each dimension and an Overall Risk Grade, "
            "(c) 3 specific Early Warning Signals the investor should track, "
            "(d) source URLs for material findings. "
            "End with a Risk Summary Verdict: LOW / MODERATE / HIGH / CRITICAL."
        ),
        agent=risk_analyst,
    )

    # ── TASK 4: Competitive Analysis ──────────────────────────────────────────
    competitive_task = Task(
        description=(
            f"Map the competitive landscape for {company} and assess its strategic position.\n\n"
            "Your analysis must cover:\n"
            f"1. DIRECT COMPETITORS: Identify {company}'s top 3–5 direct competitors. "
            "   For each: company name, revenue, market cap, growth, margins, innovation, "
            "   and source URLs. State reporting period and currency; do not estimate silently.\n"
            f"2. COMPETITIVE POSITIONING: Where does {company} stand in its market? "
            "   Leader, Challenger, Follower, or Nicher? What is its market share estimate?\n"
            f"3. COMPETITIVE MOAT: Does {company} have a durable competitive advantage? "
            "   Identify evidence of network effects, switching costs, cost advantages, "
            "   brand strength, or IP/patent moats.\n"
            f"4. COMPETITIVE THREATS: What is the most dangerous competitive threat to "
            f"   {company} in the next 2–3 years? New entrants? Tech disruption? "
            "   An existing rival gaining momentum?\n"
            f"5. STRATEGIC DIFFERENTIATION: How does {company} differentiate itself? "
            "   Is that differentiation sustainable?\n\n"
            "Use the Competitor Comparison Matrix with JSON containing: company "
            "{name, revenue, market_cap, growth, margins, innovation, source_urls}; "
            "competitors as 1-5 objects with those fields; and moat_assessment "
            "{summary, evidence, source_urls}. Use 'Not reported' for missing data. "
            "Do not infer a moat from keyword matching."
        ),
        expected_output=(
            f"A Competitive Intelligence Report for {company} with 5 sections: Direct "
            "Competitors Overview, Market Position Assessment, Competitive Moat Analysis, "
            "Key Competitive Threats, and Strategic Differentiation. Must include the "
            "Competitor Comparison Matrix tool output. End with a Competitive Strength "
            "Rating: STRONG MOAT / MODERATE MOAT / WEAK MOAT / NO MOAT, with sources."
        ),
        agent=competitive_analyst,
    )

    # ── TASK 5: Draft report (manager synthesizes all 4 reports) ─────────────
    draft_report_task = Task(
        description=(
            f"Synthesize all research findings into a final consolidated Investment Due "
            f"Diligence Report for {company}.\n\n"
            "You have received detailed reports from 4 specialist agents:\n"
            "  • Market Intelligence Analyst — market, industry, news, macro trends\n"
            "  • Financial Data Analyst — financial health, ratios, valuation\n"
            "  • Risk Assessment Specialist — risk scorecard, risk grade\n"
            "  • Competitive Intelligence Analyst — competitive landscape, moat\n\n"
            "Prepare a complete draft report with these sections:\n"
            f"1. EXECUTIVE SUMMARY (200 words): One-paragraph overview of {company}, "
            "   its investment merits and risks, and your final recommendation.\n"
            f"2. INVESTMENT THESIS (150 words): The 3 core reasons to invest (or not).\n"
            "3. MARKET & INDUSTRY SUMMARY: Key findings from the market research.\n"
            "4. FINANCIAL HEALTH SUMMARY: Key metrics and the financial health rating.\n"
            "5. RISK PROFILE SUMMARY: Overall risk grade and top 3 risks.\n"
            "6. COMPETITIVE POSITION SUMMARY: Moat rating and key competitive dynamics.\n"
            "7. FINAL RECOMMENDATION: BUY / HOLD / AVOID with a clear evidence-based "
            "   justification. Do not prescribe portfolio position sizes.\n"
            "8. KEY METRICS DASHBOARD: A table of 10 most important metrics.\n\n"
            "Cite source URLs from the specialist reports next to material claims and "
            "include a consolidated Sources section. Only cite URLs present in the "
            "specialist reports. Clearly label unsourced or estimated figures.\n"
            # The report is saved by crew.py after kickoff(), not by this agent --
            # the manager has no tools attached, so no save instruction belongs here.
        ),
        expected_output=(
            f"A complete draft Investment Due Diligence Report for {company} "
            "structured with all 8 sections above. The report should be comprehensive yet "
            "readable — an institutional investor should be able to make a decision from it. "
            "This is a draft for manager review; do not claim independent verification "
            "of figures or sources."
        ),
        context=[market_task, financial_task, risk_task, competitive_task],
    )

    # ── TASK 6: Independent retrieval and evidence assessment ─────────────────
    source_evidence_task = Task(
        description=(
            f"Independently audit material factual claims and citations in the draft "
            f"investment report for {company}. Use the Tavily Extractor tool to retrieve "
            "cited web pages; do not rely on search snippets or specialist summaries as "
            "source evidence.\n\n"
            "Select up to 10 distinct URLs, prioritizing primary sources (regulatory filings, "
            "official company releases, and regulator records) and pages supporting material "
            "financial figures, identity, and recommendation drivers. If the report cites "
            "more than 10 URLs, state which URLs were not reviewed. Submit the selected URLs "
            "together to the extraction tool. For each URL, report whether extraction returned "
            "usable page content; do not call a page accessible merely because the URL exists. "
            "If the draft has no URLs, state that no source pages could be retrieved and mark "
            "source-dependent claims UNVERIFIED.\n\n"
            "Assess up to 12 material, specific claims from the draft against the retrieved "
            "page text. Use SUPPORTED only when the text directly supports the claim, "
            "CONTRADICTED only when it directly conflicts, and UNVERIFIED when the page is "
            "unavailable, incomplete, ambiguous, or does not address the claim. Each result "
            "must include the exact URL and a short verbatim excerpt from retrieved text, or "
            "explain why evidence was unavailable. Never invent extraction results or quotes. "
            "Separate source accessibility from claim support, and identify primary vs "
            "secondary sources when the page itself makes that clear.\n\n"
            "Return a concise SOURCE EVIDENCE AUDIT with: (1) URL, source type, retrieval "
            "status, and page title for each reviewed source; (2) a claim-by-claim table "
            "containing claim, URL, verdict, and retrieved excerpt/reason; (3) URLs not "
            "reviewed due to the limit; and (4) a clear note that this is model-assisted "
            "text comparison, not proof of truth."
        ),
        expected_output=(
            "A SOURCE EVIDENCE AUDIT that reports actual extraction outcomes, identifies "
            "reviewed and unreviewed URLs, assesses material claims as SUPPORTED, "
            "CONTRADICTED, or UNVERIFIED, and includes short verbatim retrieved excerpts "
            "or a reason evidence was unavailable. No claim may be marked supported without "
            "a relevant excerpt."
        ),
        agent=source_auditor,
        context=[market_task, financial_task, risk_task, competitive_task, draft_report_task],
    )

    # ── TASK 7: Manager evaluation and final revision ────────────────────────
    final_review_task = Task(
        description=(
            f"Review and evaluate the draft investment due diligence report for {company} "
            "against the four specialist reports and source evidence audit provided in "
            "context. This is a separate "
            "quality-control pass, not a request to repeat the draft unchanged.\n\n"
            "Evaluate each item as PASS, NEEDS CAUTION, or NEEDS CORRECTION:\n"
            "1. IDENTITY: Is the official company name, ticker, and jurisdiction identified "
            "consistently and supported by the research? Flag unresolved ambiguity.\n"
            "2. COVERAGE: Are all required market, financial, risk, and competitive findings "
            "represented, including important caveats?\n"
            "3. CONSISTENCY: Do reported figures, risk grade, moat rating, and recommendation "
            "agree with the specialist reports? Identify contradictions.\n"
            "4. EVIDENCE: Are material claims supported by the supplied research? Flag "
            "unsupported precision, missing dates/sources, and unverified estimates; do not "
            "invent verification or new facts.\n"
            "5. SOURCE VERIFICATION: Incorporate the source auditor's claim-by-claim "
            "SUPPORTED / CONTRADICTED / UNVERIFIED results, preserve cited excerpts or "
            "concise source notes, flag inaccessible and unreviewed URLs, and qualify claims "
            "marked contradicted or unverified. Do not treat model-assisted comparison as "
            "proof of truth.\n"
            "6. REASONING: Does the recommendation follow from the evidence and risks? "
            "Correct unjustified certainty or position-size guidance.\n\n"
            "Resolve issues by correcting the final report where the source material supports "
            "a correction. Where it does not, preserve the uncertainty and state the evidence "
            "gap. Do not silently drop material dissent or present qualitative risk scores "
            "as a calibrated risk model. Preserve exact URLs from specialist reports; do "
            "not invent citations. Citation-link consistency is not independent fact "
            "verification. If the company's identity is unresolved or conflicting, do not "
            "make an actionable investment recommendation; use HOLD and prominently state "
            "that the identity needs user confirmation.\n\n"
            "Return the reviewed final report with all eight report sections, then a concise "
            "'SOURCE EVIDENCE REVIEW' section summarizing audited claims, retrieval "
            "failures, and unreviewed URLs, followed by a 'MANAGER REVIEW & EVALUATION' "
            "section listing the six checklist outcomes, "
            "material corrections made, and unresolved limitations. The last line of the "
            "entire response must be exactly the canonical summary format."
        ),
        expected_output=(
            f"A manager-reviewed final Investment Due Diligence Report for {company}, "
            "containing all eight report sections, a visible Manager Review & Evaluation "
            "checklist with outcomes and any corrections or unresolved evidence gaps, a "
            "Source Evidence Review, and "
            "a final line formatted as: "
            "RECOMMENDATION: [BUY/HOLD/AVOID] | RISK GRADE: [LOW/MODERATE/HIGH/CRITICAL] | "
            "MOAT: [STRONG/MODERATE/WEAK/NONE]"
        ),
        context=[
            market_task,
            financial_task,
            risk_task,
            competitive_task,
            draft_report_task,
            source_evidence_task,
        ],
    )

    all_tasks = [
        market_task,
        financial_task,
        risk_task,
        competitive_task,
        draft_report_task,
        source_evidence_task,
        final_review_task,
    ]
    return all_tasks, manager, [
        market_analyst,
        financial_analyst,
        risk_analyst,
        competitive_analyst,
        source_auditor,
    ]
