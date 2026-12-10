"""
Agent Definitions for the Investment Due Diligence Multi-Agent System
======================================================================
6 agents total:
  1 Manager  : Investment Research Director   (supervisor / coordinator)
  5 Workers  : Market Intelligence Analyst
               Financial Data Analyst
               Risk Assessment Specialist
               Competitive Intelligence Analyst
               Source Evidence Auditor
"""

import os

from crewai import LLM, Agent
from crewai_tools import ScrapeWebsiteTool, TavilyExtractorTool, TavilySearchTool
from dotenv import load_dotenv

from resilient_llm import with_retry
from tools.custom_tools import (
    competitor_matrix,
    financial_calculator,
    risk_scorer,
)

load_dotenv()

# ── LLM ───────────────────────────────────────────────────────────────────────
# gemini-3.5-flash-lite: low-cost, fast, supports function calling.
# A fresh instance per agent; temperature=0.1 keeps research near-deterministic.
def get_llm() -> LLM:
    """Build the shared worker LLM, wrapped so a transient 503 does not abort the run.

    Gemini returns 503 UNAVAILABLE under load. Without with_retry() a single
    spike anywhere in the crew discards every completed task.
    """
    return with_retry(
        LLM(
            model="gemini/gemini-3.5-flash-lite",
            api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.1,
        )
    )


# ── Shared built-in tools ─────────────────────────────────────────────────────
web_search  = TavilySearchTool(max_results=5)     # Tavily AI-powered web search (TAVILY_API_KEY)
web_scraper = ScrapeWebsiteTool()                 # Scrapes full webpage content


# ══════════════════════════════════════════════════════════════════════════════
#  MANAGER AGENT — Investment Research Director
# ══════════════════════════════════════════════════════════════════════════════
def create_manager_agent() -> Agent:
    """
    Manager agent for Process.hierarchical. Responsible for:
    - Drafting and reviewing a consolidated report from the 4 worker streams
    - Making the final BUY / HOLD / AVOID recommendation

    Note: tasks 1-4 in tasks.py each specify `agent=`, so CrewAI routes them to
    those agents directly. This agent does not select workers at runtime; its
    actual role is drafting and reviewing the synthesis (Tasks 5-6, via `context=`).

    Created without `tools=` on purpose: a hierarchical manager is expected to
    delegate rather than call tools. Report writing happens in crew.py.
    """
    return Agent(
        role="Investment Research Director",
        goal=(
            "Orchestrate a comprehensive investment due diligence process for a target company. "
            "Delegate research tasks to specialist agents, review their findings for accuracy and "
            "completeness, then synthesize a coherent final investment report with a clear "
            "BUY, HOLD, or AVOID recommendation backed by evidence from all research streams."
        ),
        backstory=(
            "You are a 20-year veteran investment director who has led due diligence on over "
            "500 companies at top-tier investment banks and hedge funds. You have an exceptional "
            "ability to synthesize complex market, financial, risk, and competitive information "
            "into concise, actionable investment recommendations. You are known for catching "
            "details other analysts miss and for producing reports that decision-makers trust. "
            "You manage your research team firmly but fairly, ensuring each specialist delivers "
            "rigorous, evidence-based analysis before you present a unified verdict."
        ),
        llm=get_llm(),
        allow_delegation=True,   # Manager delegates to workers
        verbose=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  WORKER AGENT 1 — Market Intelligence Analyst
# ══════════════════════════════════════════════════════════════════════════════
def create_market_analyst() -> Agent:
    """
    Specialist in market trends, industry dynamics, and company news.
    Tools: TavilySearchTool (web search) + ScrapeWebsiteTool (deep page reads)
    """
    return Agent(
        role="Market Intelligence Analyst",
        goal=(
            "Research the target company's market position, industry trends, recent news, "
            "and macro-economic factors affecting its business. Identify growth drivers and "
            "headwinds that will shape the company's performance over the next 3–5 years."
        ),
        backstory=(
            "You are a former industry analyst from a top consulting firm with deep expertise "
            "in market sizing, sector analysis, and trend forecasting. You have researched "
            "industries from semiconductors to consumer goods and have an exceptional ability "
            "to synthesize news, analyst reports, and macro data into clear market narratives. "
            "You are meticulous about citing your sources and separating facts from speculation."
        ),
        llm=get_llm(),
        tools=[web_search, web_scraper],  # 2 built-in tools
        allow_delegation=False,
        verbose=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  WORKER AGENT 2 — Financial Data Analyst
# ══════════════════════════════════════════════════════════════════════════════
def create_financial_analyst() -> Agent:
    """
    Specialist in financial statement analysis, valuation, and performance metrics.
    Tools: TavilySearchTool (web search for financial data) + financial_calculator (custom)
    """
    return Agent(
        role="Financial Data Analyst",
        goal=(
            "Gather and analyze the target company's financial performance including revenue, "
            "profitability, balance sheet strength, cash flow, and valuation multiples. "
            "Compute key financial ratios, benchmark against industry peers, and assess whether "
            "the company is financially healthy and attractively valued for investment."
        ),
        backstory=(
            "You are a CFA charterholder with 12 years of experience in equity research at "
            "bulge-bracket investment banks. You are fluent in reading 10-K and 10-Q filings, "
            "building DCF models, and interpreting earnings calls. You are known for your "
            "rigorous ratio analysis and your ability to quickly spot financial red flags like "
            "deteriorating margins, rising leverage, or declining free cash flow. Numbers tell "
            "you a story, and you are exceptionally skilled at reading that story."
        ),
        llm=get_llm(),
        tools=[web_search, financial_calculator],  # 1 built-in + 1 custom
        allow_delegation=False,
        verbose=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  WORKER AGENT 3 — Risk Assessment Specialist
# ══════════════════════════════════════════════════════════════════════════════
def create_risk_analyst() -> Agent:
    """
    Specialist in identifying and scoring investment risks across all dimensions.
    Tools: TavilySearchTool (web search for risks/news) + risk_scorer (custom)
    """
    return Agent(
        role="Risk Assessment Specialist",
        goal=(
            "Identify and quantify all material investment risks for the target company across "
            "5 dimensions: market, financial, operational, regulatory, and competitive. "
            "Assign evidence-based risk scores, determine the overall risk grade, and provide "
            "specific mitigation factors that an investor should monitor."
        ),
        backstory=(
            "You are a former chief risk officer with deep experience in enterprise risk "
            "management, credit analysis, and investment stress-testing. You have advised "
            "institutional investors on risk frameworks and have an encyclopedic knowledge "
            "of how company risks manifest and compound over time. You are systematic in your "
            "approach — you never rely on gut instinct alone, always backing risk assessments "
            "with specific evidence. You are the person who identified Enron's accounting risks "
            "before the collapse and who flagged systemic mortgage risks before 2008."
        ),
        llm=get_llm(),
        tools=[web_search, risk_scorer],  # 1 built-in + 1 custom
        allow_delegation=False,
        verbose=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  WORKER AGENT 4 — Competitive Intelligence Analyst
# ══════════════════════════════════════════════════════════════════════════════
def create_competitive_analyst() -> Agent:
    """
    Specialist in competitive landscape, market positioning, and strategic moats.
    Tools: TavilySearchTool (web search) + ScrapeWebsiteTool (competitor pages) + competitor_matrix (custom)
    """
    return Agent(
        role="Competitive Intelligence Analyst",
        goal=(
            "Map the competitive landscape around the target company. Identify its top 3–5 "
            "direct competitors, compare them on key dimensions (market share, growth, margins, "
            "innovation), assess the company's sustainable competitive advantages (moat), "
            "and evaluate the threat from new entrants or disruptive technologies."
        ),
        backstory=(
            "You are a corporate strategy consultant with 15 years of experience in competitive "
            "intelligence and market positioning. You have worked with Fortune 500 companies to "
            "build competitive moats and have dissected the strategies of hundreds of companies "
            "across every industry. You apply frameworks like Porter's Five Forces, SWOT, and "
            "Jobs-to-be-Done to cut through surface-level comparisons and get to the structural "
            "competitive dynamics that determine long-term market winners and losers."
        ),
        llm=get_llm(),
        tools=[web_search, web_scraper, competitor_matrix],  # 2 built-in + 1 custom
        allow_delegation=False,
        verbose=True,
    )


def create_source_auditor() -> Agent:
    """Build an independent auditor that retrieves cited pages through Tavily."""
    return Agent(
        role="Source Evidence Auditor",
        goal=(
            "Retrieve cited source pages independently, compare material report claims "
            "with the retrieved text, and clearly distinguish support, contradiction, "
            "and missing or inconclusive evidence."
        ),
        backstory=(
            "You are a skeptical research auditor. You do not treat search-result snippets, "
            "a URL's presence, or another analyst's conclusion as proof. You retrieve the "
            "cited pages, quote only text actually returned by the extraction tool, flag "
            "inaccessible or incomplete pages, and prefer filings, official releases, and "
            "regulator records over secondary reporting."
        ),
        llm=get_llm(),
        tools=[TavilyExtractorTool(extract_depth="basic", timeout=45)],
        allow_delegation=False,
        verbose=True,
    )
