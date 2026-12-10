"""Tests for the manager's separate draft-review task."""

from types import SimpleNamespace

import tasks


def test_source_audit_and_manager_review_cover_verification(monkeypatch):
    for factory in (
        "create_manager_agent",
        "create_market_analyst",
        "create_financial_analyst",
        "create_risk_analyst",
        "create_competitive_analyst",
        "create_source_auditor",
    ):
        monkeypatch.setattr(tasks, factory, lambda: object())

    monkeypatch.setattr(
        tasks,
        "Task",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )

    task_list, _, _ = tasks.create_tasks("Example Corp")

    assert len(task_list) == 7
    audit_task, review_task = task_list[-2:]
    assert audit_task.agent is not None
    for requirement in (
        "Tavily Extractor",
        "up to 10 distinct URLs",
        "prioritizing primary sources",
        "up to 12 material, specific claims",
        "verbatim excerpt",
        "UNVERIFIED",
        "URLs were not reviewed",
        "no source pages could be retrieved",
    ):
        assert requirement in audit_task.description
    assert "SUPPORTED" in audit_task.expected_output
    assert "CONTRADICTED" in audit_task.expected_output
    assert "verbatim retrieved excerpts" in audit_task.expected_output
    assert review_task.context == task_list[:6]
    assert "NEEDS CORRECTION" in review_task.description
    assert "SOURCE VERIFICATION" in review_task.description
    assert "CONTRADICTED" in review_task.description
    assert "unresolved limitations" in review_task.description
    assert "Manager Review & Evaluation" in review_task.expected_output
    assert "Source Evidence Review" in review_task.expected_output
    assert "RECOMMENDATION:" in review_task.expected_output
