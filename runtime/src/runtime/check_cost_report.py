"""Read-only per-check verification-cost reporting.

The report aggregates the per-check duration and distinct-tree facts that
:class:`sdk.workproducts.WorkProductCheck` already persists. It groups
repeated runs by ``(checked_tree_sha, argv)`` so an operator can see a
reuse-eligibility signal, not a cache.

Boundary
--------
``check_cost_report`` is a small pure reporting layer over ``sdk``. It does
not inspect or execute checks, select or skip them, or maintain any cache.
Read-only report-time aggregation only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from sdk.workproducts import WorkProduct, WorkProductCheck

__all__ = [
    "CheckCostEntry",
    "CheckCostRepeat",
    "CheckCostReport",
    "aggregate_check_costs",
    "render_check_cost_report",
]


@dataclass(frozen=True)
class CheckCostRepeat:
    """One repeated identical-tree, identical-definition run group."""

    checked_tree_sha: str
    definition: tuple[str, ...]
    run_count: int
    total_duration_ms: int
    artifact_ids: tuple[str, ...]


@dataclass(frozen=True)
class CheckCostEntry:
    """Per-check duration and distinct-tree summary across all artifacts."""

    check_id: str
    run_count: int
    total_duration_ms: int
    min_duration_ms: int
    max_duration_ms: int
    distinct_tree_shas: int
    repeated: tuple[CheckCostRepeat, ...]


@dataclass(frozen=True)
class CheckCostReport:
    """Read-only summary of per-check verification cost."""

    artifact_count: int
    check_run_count: int
    total_duration_ms: int
    entries: tuple[CheckCostEntry, ...]


def aggregate_check_costs(artifacts: Iterable[WorkProduct]) -> CheckCostReport:
    """Aggregate persisted ``WorkProductCheck`` rows into a read-only summary."""

    artifact_count = 0
    check_run_count = 0
    total_duration_ms = 0
    runs_by_check: dict[str, list[tuple[WorkProduct, WorkProductCheck]]] = {}
    tree_runs_by_check: dict[str, dict[tuple[str, tuple[str, ...]], list[str]]] = {}

    for artifact in artifacts:
        artifact_count += 1
        for check_key, check in artifact.checks.items():
            check_id = check.check_id or check_key
            check_run_count += 1
            total_duration_ms += max(0, check.duration_ms)
            runs_by_check.setdefault(check_id, []).append((artifact, check))
            definition = tuple(str(argument) for argument in check.argv)
            identity = (check.checked_tree_sha, definition)
            tree_runs_by_check.setdefault(check_id, {}).setdefault(identity, []).append(
                artifact.artifact_id
            )

    entries: list[CheckCostEntry] = []
    for check_id in sorted(runs_by_check):
        runs = runs_by_check[check_id]
        durations = [max(0, check.duration_ms) for _, check in runs]
        distinct_tree_shas = len({check.checked_tree_sha for _, check in runs})
        repeated: list[CheckCostRepeat] = []
        for (checked_tree_sha, definition), artifact_ids in sorted(
            tree_runs_by_check[check_id].items()
        ):
            if len(artifact_ids) <= 1:
                continue
            repeated.append(
                CheckCostRepeat(
                    checked_tree_sha=checked_tree_sha,
                    definition=definition,
                    run_count=len(artifact_ids),
                    total_duration_ms=sum(
                        max(0, check.duration_ms)
                        for artifact, check in runs
                        if artifact.artifact_id in artifact_ids
                        and check.checked_tree_sha == checked_tree_sha
                        and tuple(str(argument) for argument in check.argv) == definition
                    ),
                    artifact_ids=tuple(sorted(set(artifact_ids))),
                )
            )
        entries.append(
            CheckCostEntry(
                check_id=check_id,
                run_count=len(runs),
                total_duration_ms=sum(durations),
                min_duration_ms=min(durations),
                max_duration_ms=max(durations),
                distinct_tree_shas=distinct_tree_shas,
                repeated=tuple(repeated),
            )
        )

    return CheckCostReport(
        artifact_count=artifact_count,
        check_run_count=check_run_count,
        total_duration_ms=total_duration_ms,
        entries=tuple(entries),
    )


def render_check_cost_report(report: CheckCostReport) -> str:
    """Render a concise read-only summary for the operator."""

    repeated_group_count = sum(len(entry.repeated) for entry in report.entries)
    if report.artifact_count == 0:
        return "No work products recorded; so no per-check durations yet."
    if report.check_run_count == 0:
        return "No checks recorded; so no per-check durations yet."

    repeated_note = ""
    if repeated_group_count:
        repeated_note = f", {repeated_group_count} repeated-tree group(s)"

    lines = [
        f"## Check-cost summary (read-only), {report.artifact_count} artifact(s)",
        (
            f"- Check runs: {report.check_run_count}, "
            f"total {report.total_duration_ms} ms{repeated_note}"
        ),
    ]
    for entry in report.entries:
        average_duration_ms = entry.total_duration_ms // entry.run_count
        lines.append(
            f"- {entry.check_id}: {entry.run_count} run(s), "
            f"{entry.total_duration_ms} ms total, avg {average_duration_ms} ms, "
            f"min {entry.min_duration_ms} ms, max {entry.max_duration_ms} ms, "
            f"{entry.distinct_tree_shas} tree(s), "
            f"{len(entry.repeated)} repeated-tree group(s)"
        )
        for repeated in entry.repeated:
            definition = " ".join(repeated.definition) or "(no argv)"
            tree_sha = repeated.checked_tree_sha[:12] or "(empty tree)"
            artifact_ids = ", ".join(repeated.artifact_ids) or "(no artifacts)"
            lines.append(
                f"  - tree `{tree_sha}` x{repeated.run_count} "
                f"({repeated.total_duration_ms} ms) via `{definition}` "
                f"in artifacts {artifact_ids}"
            )
    return "\n".join(lines)
