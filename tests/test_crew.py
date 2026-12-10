from types import SimpleNamespace

import pytest

import crew


def test_crew_saves_with_explicit_company_and_returns_quality_check(monkeypatch):
    source = "https://example.com/filing"
    tasks = [
        SimpleNamespace(output=SimpleNamespace(raw=f"Sources: {source}"))
        for _ in range(4)
    ] + [
        SimpleNamespace(output=None),
        SimpleNamespace(output=SimpleNamespace(raw="SOURCE EVIDENCE AUDIT: one claim UNVERIFIED")),
        SimpleNamespace(output=None),
    ]
    final_report = (
        f"Sources: {source}\n"
        "SOURCE EVIDENCE REVIEW: One claim remains UNVERIFIED.\n"
        "RECOMMENDATION: HOLD | RISK GRADE: MODERATE | MOAT: WEAK"
    )
    saved = {}
    progress_updates = []

    class FakeCrew:
        def __init__(self, **kwargs):
            assert len(kwargs["tasks"]) == 7
            self.tasks = kwargs["tasks"]

        def kickoff(self, inputs):
            assert inputs == {"company": "Example Corp"}
            for task in self.tasks:
                task.callback(None)
            return final_report

    class FakeFormatter:
        @staticmethod
        def run(**kwargs):
            saved.update(kwargs)
            return "Report saved"

    monkeypatch.setattr(crew, "_validate_gemini_key", lambda: None)
    monkeypatch.setattr(crew, "create_tasks", lambda company: (tasks, object(), []))
    monkeypatch.setattr(crew, "Crew", FakeCrew)
    monkeypatch.setattr(crew, "report_formatter", FakeFormatter)

    result = crew.InvestmentResearchCrew(
        " Example Corp ",
        task_progress_callback=progress_updates.append,
    ).run()

    assert saved == {"report_content": final_report, "company": "Example Corp"}
    assert progress_updates == list(range(1, 8))
    assert result["quality_check"]["status"] == "PASS"
    assert result["report_output"] == "Report saved"
    assert result["market"] == f"Sources: {source}"
    assert result["source_audit"] == "SOURCE EVIDENCE AUDIT: one claim UNVERIFIED"


@pytest.mark.parametrize("company", ["", "  ", "x" * 121])
def test_crew_rejects_empty_or_overlong_company_names(company):
    with pytest.raises(ValueError):
        crew.InvestmentResearchCrew(company)
