# AI Investment Due Diligence System
### Hierarchical Multi-Agent Crew | CrewAI + Gemini + Tavily

A multi-agent system that researches a company across four analytical dimensions — market, financials, risk, and competition — then has a manager draft and evaluate an investment due diligence report with a BUY / HOLD / AVOID recommendation.

Built with **CrewAI** using `Process.hierarchical`: four specialist agents research the company, a separate source auditor retrieves and compares cited pages, and the manager drafts, evaluates, and revises the final report.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://multi-agent-investment-research.streamlit.app/)

---

## Problem It Addresses

Investment research on a single company normally means pulling together market context, financial statements, risk factors, and competitive positioning from many separate sources. This project automates the gathering and structuring of that research into a consistent report format.

Available two ways: a command-line entry point and a Streamlit web interface.

## Screenshots

### Live analysis progress

![Investment analysis in progress](screenshot/ui2.png)

### Report view

![Generated investment report](screenshot/ui3.png)

## Architecture

```
                    Investment Research Director (Manager Agent)
                    Process.hierarchical — orchestrates & synthesizes
                    No tools attached · allow_delegation=True
                                      │
        ┌─────────────────┬───────────┴───────────┬─────────────────┐
        ▼                 ▼                       ▼                 ▼
  Market            Financial Data           Risk Assessment   Competitive
  Intelligence      Analyst                  Specialist        Intelligence
  Analyst           [Task 2]                 [Task 3]          Analyst
  [Task 1]                                                     [Task 4]
        │                 │                       │                 │
  TavilySearch      TavilySearch             TavilySearch      TavilySearch
  ScrapeWebsite     financial_calculator     risk_scorer       ScrapeWebsite
                                                               competitor_matrix
        │                 │                       │                 │
        └─────────────────┴───────────┬───────────┴─────────────────┘
                                      │
                           context = [Tasks 1..4]
                                      ▼
                        ┌─────────────────────────────┐
                        │  Manager Agent — Task 5     │
                        │  Drafts synthesized report  │
                        └──────────────┬──────────────┘
                                       ▼
                        ┌─────────────────────────────┐
                        │  Source Auditor — Task 6    │
                        │  Retrieves cited pages and │
                        │  assesses claim evidence    │
                        └──────────────┬──────────────┘
                                       ▼
                        ┌─────────────────────────────┐
                        │  Manager Agent — Task 7     │
                        │  Evaluates & revises report │
                        └──────────────┬──────────────┘
                                       │
                        crew.py calls report_formatter
                                       ▼
                   output/investment_report_<slug>_<timestamp>.txt
```

## Agents

| # | Role | Type | Responsibility | Tools |
|---|------|------|----------------|-------|
| M | **Investment Research Director** | Manager | Drafts a synthesis, then evaluates coverage, consistency, evidence quality, and recommendation against the four worker reports and source audit before revising the final report | *None attached* |
| 1 | **Market Intelligence Analyst** | Worker | Market position, industry trends, recent news, macro factors, growth catalysts | `TavilySearchTool`, `ScrapeWebsiteTool` |
| 2 | **Financial Data Analyst** | Worker | Revenue, profitability, balance sheet, cash flow, valuation, ratios | `TavilySearchTool`, `financial_calculator` |
| 3 | **Risk Assessment Specialist** | Worker | Risk identification across 5 dimensions, scoring, early warning signals | `TavilySearchTool`, `risk_scorer` |
| 4 | **Competitive Intelligence Analyst** | Worker | Competitors, market position, moat, competitive threats, differentiation | `TavilySearchTool`, `ScrapeWebsiteTool`, `competitor_matrix` |
| 5 | **Source Evidence Auditor** | Worker | Retrieves up to 10 cited pages, prioritizes primary sources, and assesses up to 12 material claims as supported, contradicted, or unverified with excerpts | `TavilyExtractorTool` |

All six agents use `gemini/gemini-3.5-flash-lite` at `temperature=0.1`. CrewAI planning is disabled; the manager's draft and review tasks use the manager agent's LLM.

Workers have `allow_delegation=False` — they execute their assigned task and do not re-delegate.

## Tools

### Built-in CrewAI tools (3 in active use)

| Tool | Used by | Purpose |
|------|---------|---------|
| `TavilySearchTool(max_results=5)` | All 4 workers | Web search for current company and industry data |
| `ScrapeWebsiteTool()` | Market + Competitive analysts | Reads full page content from company and competitor sites |
| `TavilyExtractorTool(extract_depth="basic")` | Source Evidence Auditor | Retrieves text from cited pages so a separate agent can compare source passages with report claims |

### Custom tools (4, defined in `tools/custom_tools.py`)

| Tool | Decorated name | Wired to | Purpose |
|------|----------------|----------|---------|
| `financial_calculator` | `Financial Metrics Calculator` | Financial Analyst | Parses financial figures from text (handles `billion` / `M` / `K` suffixes) and computes net margin, gross margin, ROE, ROA, Debt-to-Equity, Current Ratio, P/E, and Debt/EBITDA without unsupported industry-wide health labels |
| `risk_scorer` | `Risk Score Generator` | Risk Analyst | Validates five analyst-assigned 1–10 risk scores with per-dimension rationale, evidence, and optional source URLs; grades are qualitative, not calibrated |
| `competitor_matrix` | `Competitor Comparison Matrix` | Competitive Analyst | Renders supplied company/competitor facts and sources; missing values are labeled rather than guessed |
| `report_formatter` | `Investment Report Formatter` | **Not wired to an agent** — called directly from `crew.py` after `kickoff()` | Uses the explicit company name for a safe filename, adds a timestamp/disclaimer, and raises a visible error if writing fails |

## Project Structure

```
Multi_Agent/
├── main.py                     # CLI entry point
├── app.py                      # Streamlit web interface
├── agents.py                   # 6 agent definitions + shared tool instances
├── tasks.py                    # 7 task definitions; create_tasks() also builds the agents
├── crew.py                     # InvestmentResearchCrew — crew assembly and kickoff
├── report_quality.py           # Citation-link consistency and verdict-format checks
├── run_store.py                # Bounded, thread-safe background result store
├── tools/
│   ├── __init__.py             # Re-exports the 4 custom tools
│   └── custom_tools.py         # 4 custom @tool implementations
├── screenshot/                 # UI screenshots used in this README
├── output/                     # Auto-created on import; reports written here
├── .env                        # Your API keys — never commit this
├── .env.example                # Key template
├── requirements.txt
├── requirements-dev.txt        # Test runner plus runtime requirements
└── README.md
```

## Setup

### 1. Virtual environment

```bash
cd Multi_Agent
python -m venv venv

venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For tests and development tooling:

```bash
pip install -r requirements-dev.txt
pytest -q
```

### 3. API keys

```bash
copy .env.example .env         # Windows
cp .env.example .env           # macOS / Linux
```

Then edit `.env`:

```
GEMINI_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```

| Key | Required | Where to get it |
|-----|----------|-----------------|
| `GEMINI_API_KEY` | Yes | https://aistudio.google.com/apikey |
| `TAVILY_API_KEY` | Yes | https://app.tavily.com |

Both services offer a free tier. `main.py` validates that both keys are present before starting and exits with setup instructions if either is missing.

## Running

### Command line

```bash
python main.py                 # prompts for a company name
python main.py Tesla           # or pass it as an argument
```

### Streamlit interface

```bash
streamlit run app.py
```

The Streamlit app submits work to a process-wide pool of four analysis workers and polls a bounded, thread-safe result store. While analysis runs, the UI shows measured elapsed time and task-callback-driven agent statuses beside an indeterminate progress indicator; when the report is ready, it shows the exact local completion time and total duration.

A run makes a series of LLM and search calls across six tasks, so expect it to take several minutes. Actual runtime has not been formally benchmarked and will vary with API latency and rate limits.

## Output

`report_formatter` writes a timestamped text file to `output/`:

```
output/investment_report_<company-slug>_<YYYYMMDD_HHMMSS_microseconds>.txt
```

The file contains a generated header, the manager's consolidated report, and a disclaimer footer. The same report is printed to the console (CLI) or rendered in the browser (Streamlit).

`InvestmentResearchCrew.run()` returns a dict with these keys:

```python
{
    "company":     str,   # trimmed target company name
    "market":      str,   # Task 1 raw output
    "financial":   str,   # Task 2 raw output
    "risk":        str,   # Task 3 raw output
    "competitive": str,   # Task 4 raw output
    "final":       str,   # manager-reviewed report (str of CrewOutput)
    "source_audit": str, # retrieved-page and claim-evidence audit
    "quality_check": dict, # citation-link and verdict-format checks
    "report_output": str,  # save confirmation or explicit save error
    "timestamp":   str,    # "YYYY-MM-DD HH:MM"
}
```

The report contains 8 investment-analysis sections plus a **Source Evidence Review** summarizing retrieved-page results and a **Manager Review & Evaluation** checklist listing review outcomes, corrections, and unresolved evidence gaps. The UI also displays the source audit separately. The application checks that final-report links appeared in specialist reports and that the verdict line has the expected format. The final line is formatted as:

```
RECOMMENDATION: [BUY/HOLD/AVOID] | RISK GRADE: [LOW/MODERATE/HIGH/CRITICAL] | MOAT: [STRONG/MODERATE/WEAK/NONE]
```

## Execution Flow

```mermaid
flowchart TD
    A["main.py or app.py<br/>Validate API keys and collect company"] --> B["InvestmentResearchCrew(company).run()"]
    B --> C["create_tasks(company)<br/>Create 6 agents and 7 tasks"]
    C --> D["Assemble hierarchical crew<br/>Specialists in agents[]; manager in manager_agent<br/>planning=False"]
    D --> E["crew.kickoff(inputs)<br/>Pass the company name"]

    subgraph Research["Assigned specialist research"]
        direction TB
        T1["Task 1: Market research"]
        T2["Task 2: Financial analysis"]
        T3["Task 3: Risk assessment"]
        T4["Task 4: Competitive analysis"]
        T1 --> T2 --> T3 --> T4
    end

    E --> T1
    T4 --> T5["Task 5: Manager drafts synthesis<br/>using Tasks 1-4"]
    T5 --> T6["Task 6: Source auditor retrieves up to 10 cited pages<br/>and assesses up to 12 material claims"]
    T6 --> T7["Task 7: Manager evaluates and revises report<br/>qualifies claims and notes evidence gaps"]
    T7 --> F["crew.py calls report_formatter<br/>and writes report to output/"]
    F --> G["run() returns result dict"]
    G --> H["CLI or Streamlit displays result"]
```

**On delegation:** tasks 1–4 each specify `agent=`, so CrewAI routes them to those agents rather than leaving the choice to the manager. The manager handles the two synthesis and quality-control tasks; it does not dynamically select workers. Removing the `agent=` assignments would hand routing to the manager, at the cost of predictability.

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| `Process.hierarchical` | A manager agent drafts from all four research streams, a separate auditor retrieves sources, then the manager reviews the draft and audit |
| `manager_agent=` separate from `agents=[]` | Required by CrewAI — a manager agent must not also appear in the worker list |
| `gemini-3.5-flash-lite` | Low-cost, fast, supports function calling; adequate for high-volume agentic steps |
| `temperature=0.1` on workers | Research tasks should be as deterministic as the model allows |
| `allow_delegation=False` on workers | Workers execute their task; only the manager delegates |
| `context=[task1..task4]` on Task 5 | Gives the manager all four research outputs for its draft |
| `context=[task1..task5]` on Task 6 | Gives the source auditor research and draft material to select URLs and claims for retrieval |
| `context=[task1..task6]` on Task 7 | Gives the manager research, draft, and retrieved-source audit for final evaluation and revision |
| `memory=False` | Each run is stateless — no cross-run contamination between companies |
| `max_rpm=10` | Keeps the crew inside Gemini and Tavily free-tier rate limits |
| Custom tools as `@tool` functions | Lightweight, no class boilerplate, easy to unit test in isolation |
| `report_formatter` called from `crew.py` | The manager has no tools attached, so file writing happens after `kickoff()` returns |

## Known Limitations

These safeguards reduce known failure modes, but the system is still research assistance—not a verified financial-data product:

- **Entity identification is research-based, not deterministic.** The market analyst is instructed to report legal name/ticker/jurisdiction and flag ambiguity, but a model can still identify the wrong entity. Supply a ticker when names are ambiguous and verify the identity.
- **Financial figures are still sourced by the research agent, not a financial-data API.** Prompts now prioritize filings and require period/currency/source URLs, but private-company data and unavailable filings may remain estimates or missing. The calculator checks arithmetic only.
- **Source evidence comparison is not proof of truth.** The auditor retrieves at most 10 cited pages using Tavily and an AI agent compares up to 12 selected claims with the extracted text. Page extraction can fail or omit relevant content; the agent can misread evidence; sources can be inaccurate or outdated; and URLs beyond the limit are not reviewed. Treat verdicts as research flags, not independent fact certification.
- **Risk scores are qualitative analyst judgments.** The tool now requires a score, rationale, and evidence per dimension and computes the displayed average transparently; scores are not statistically calibrated or independently validated.
- **Competitor facts remain research-agent supplied.** The matrix renders provided facts and citations and exposes missing values, but does not independently fetch market data.
- **Automated tests do not call live APIs.** They cover calculations, structured tools, report-quality checks, crew wiring, and concurrent result storage; a live CrewAI/Gemini/Tavily run is still an operational check.
- **Direct dependencies are pinned** in `requirements.txt`; transitive packages are still resolved by pip, so use a generated deployment lock file for strict environment reproducibility.
- **Streamlit job state is process-local.** It safely supports concurrent sessions in one process with a bounded result store and four analysis workers. Multi-process deployments need a shared task queue/store.

**This system is for research and educational purposes. Its output is not financial advice and should not be used to make investment decisions.**

## References

- [CrewAI Hierarchical Process](https://docs.crewai.com/en/learn/hierarchical-process)
- [CrewAI Custom Tools](https://docs.crewai.com/en/concepts/tools)
- [Gemini 3.5 Flash-Lite model card](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite)
- [Tavily Search API](https://docs.tavily.com)
