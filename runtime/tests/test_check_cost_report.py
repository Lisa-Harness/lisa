"""Tests for the read-only per-check verification-cost report."""

from __future__ import annotations

from runtime.check_cost_report import (
    aggregate_check_costs,
    render_check_cost_report,
)
from sdk.workproducts import WorkProduct, WorkProductCheck


def _artifact(
    artifact_id: str,
    checks: dict[str, WorkProductCheck],
) -> WorkProduct:
    return WorkProduct(
        artifact_id=artifact_id,
        workspace_id="workspace",
        user_id="user",
        user_slug="user",
        surface_type="personal_dm",
        surface_id="surface",
        session_plan_digest="plan",
        source_root="C:/repo",
        branch="lisa/change",
        checks=checks,
    )


def _check(tree_sha: str) -> WorkProductCheck:
    return WorkProductCheck(
        check_id="unit",
        revision=1,
        status="passed",
        argv=["uv", "run", "pytest"],
        duration_ms=100,
        checked_tree_sha=tree_sha,
    )


def test_no_artifacts_renders_empty_report() -> None:
    """No work products yields a read-only empty report."""

    report = aggregate_check_costs([])
    text = render_check_cost_report(report)
    assert "No work products recorded" in text


def test_no_checks_renders_empty_report() -> None:
    """An artifact with no checks yields a read-only empty report."""

    report = aggregate_check_costs([_artifact("a", {})])
    text = render_check_cost_report(report)
    assert "No checks recorded" in text


def test_repeated_tree_runs_flagged_and_durations_summed() -> None:
    """Repeated identical tree + definition runs are surfaced once per group."""

    artifact_one = _artifact("a1", {"unit": _check("aaaabbbbcccc")})
    artifact_two = _artifact("a2", {"unit": _check("aaaabbbbcccc")})

    report = aggregate_check_costs([artifact_one, artifact_two])
    text = render_check_cost_report(report)
    assert "unit: 2 run(s)" in text
    assert "total 200 ms" in text
    assert "1 repeated-tree group(s)" in text
    assert "tree `aaaabbbbcccc`" in text
    assert "a1, a2" in text


def test_distinct_tree_runs_not_flagged() -> None:
    """Similar run counts on different trees are not flagged as repeated."""

    artifact_one = _artifact("a1", {"unit": _check("aaaabbbbcccc")})
    artifact_two = _artifact("a2", {"unit": _check("ddddeeeeffff")})

    report = aggregate_check_costs([artifact_one, artifact_two])
    text = render_check_cost_report(report)
    assert "unit: 2 run(s)" in text
    assert "0 repeated-tree group(s)" in text
    assert "aaaabbbbcccc" not in text
