"""
Crew Assembly — Investment Due Diligence Multi-Agent System
===========================================================
Assembles all agents and tasks into a CrewAI Crew with Process.hierarchical.

Hierarchy:
  Investment Research Director (Manager)
  ├── Market Intelligence Analyst        [Task 1]
  ├── Financial Data Analyst             [Task 2]
  ├── Risk Assessment Specialist         [Task 3]
  ├── Competitive Intelligence Analyst   [Task 4]
  ├── Manager drafts report              [Task 5, context=Tasks 1-4]
  ├── Source Evidence Auditor             [Task 6, retrieves and checks cited claims]
  └── Manager reviews and revises         [Task 7, context=Tasks 1-6]

Research and source-audit tasks are pre-assigned in tasks.py. The manager handles
the draft and final review rather than dynamically selecting research workers.
"""

import os
from collections.abc import Callable
from datetime import datetime

from crewai import Crew, Process
from dotenv import load_dotenv

from report_quality import check_report_quality
from tasks import create_tasks
from tools.custom_tools import report_formatter

# Load .env before anything reads environment variables
load_dotenv()


def _validate_gemini_key() -> None:
    """Fail before constructing agents if the required Gemini key is missing."""
    if not os.getenv("GEMINI_API_KEY", "").strip():
        raise RuntimeError(
            "GEMINI_API_KEY is empty or not set. Add your real key to the .env file "
            "in the project root, e.g. GEMINI_API_KEY=your-key-here"
        )


class InvestmentResearchCrew:
    """
    Hierarchical multi-agent crew for company investment due diligence.

    Usage:
        crew = InvestmentResearchCrew("Apple Inc")
        result = crew.run()
    """

    def __init__(
        self,
        company: str,
        task_progress_callback: Callable[[int], None] | None = None,
    ):
        if not isinstance(company, str):
            raise TypeError("company must be a string")
        self.company = company.strip()
        if not self.company:
            raise ValueError("company must not be empty")
        if len(self.company) > 120:
            raise ValueError("company name must be 120 characters or fewer")
        self.task_progress_callback = task_progress_callback

    def run(self) -> dict:
        """
        Kick off the crew.
        Returns a dict with per-agent outputs and the final consolidated report.
        Keys: company, market, financial, risk, competitive, final, timestamp
        """
        print(f"\n{'='*65}")
        print("  INVESTMENT DUE DILIGENCE CREW")
        print(f"  Target Company : {self.company}")
        print("  Process        : Hierarchical")
        print("  Agents         : 1 Manager + 4 Researchers + 1 Source Auditor")
        print("  Tasks          : 7 (4 research / draft / source audit / final review)")
        print(f"{'='*65}\n")

        _validate_gemini_key()

        # Instantiate tasks + agents
        tasks, manager_agent, worker_agents = create_tasks(self.company)
        if self.task_progress_callback is not None:
            for index, task in enumerate(tasks):
                task.callback = (
                    lambda _output, completed=index + 1:
                    self.task_progress_callback(completed)
                )

        # ── Assemble the crew ─────────────────────────────────────────────────
        # KEY DESIGN:
        #   - researchers and the source auditor go in `agents=[]`
        #   - manager agent goes in `manager_agent=`  (NOT in agents list)
        #   - process=Process.hierarchical enables manager-led orchestration
        #   - manager draft and review tasks have no agent=, so the manager runs them
        #   - review context includes research, manager draft, and retrieved source audit
        crew = Crew(
            agents=worker_agents,          # 4 researchers + source auditor
            tasks=tasks,                   # 4 worker + 2 manager tasks
            manager_agent=manager_agent,   # 1 supervisor (not in agents list)
            process=Process.hierarchical,  # Manager-led orchestration
            verbose=True,
            planning=False,
            memory=False,                  # Stateless per run (no cross-run memory)
            max_rpm=10,                    # Rate limit; adjust to your Gemini tier
        )

        # ── Run the crew ──────────────────────────────────────────────────────
        crew_output = crew.kickoff(inputs={"company": self.company})
        if crew_output is None or not str(crew_output).strip():
            raise RuntimeError("Crew completed without producing a final report")

        # crew_output is the last task: the manager's reviewed final report.
        final_report = str(crew_output).strip()
        def _raw(task) -> str:
            """Safely extract raw string from a TaskOutput."""
            if task.output is None:
                return ""
            return getattr(task.output, "raw", None) or str(task.output)

        research_reports = [_raw(task) for task in tasks[:4]]
        source_audit = _raw(tasks[5])
        quality_check = check_report_quality(
            final_report,
            research_reports,
            source_audit=source_audit,
        )
        if quality_check["status"] != "PASS":
            print("⚠️ Report quality check needs review:")
            for issue in quality_check["issues"]:
                print(f"   - {issue}")
        else:
            print(
                "✅ Citation links match the specialist reports "
                "(see the separate model-assisted source evidence audit for retrieved-page checks)."
            )

        # File writing is programmatic because the manager has no tools attached.
        try:
            report_output = report_formatter.run(
                report_content=final_report,
                company=self.company,
            )
        except OSError as exc:
            report_output = f"⚠️ Could not save report: {exc}"
        print(report_output)

        return {
            "company":     self.company,
            "market":      research_reports[0],
            "financial":   research_reports[1],
            "risk":        research_reports[2],
            "competitive": research_reports[3],
            "final":       final_report,
            "source_audit": source_audit,
            "quality_check": quality_check,
            "report_output": report_output,
            "timestamp":   datetime.now().strftime("%Y-%m-%d %H:%M"),
        }