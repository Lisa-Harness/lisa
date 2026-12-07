"""Read-only ``/checkcosts`` — the operator's per-check verification-cost view.

The command is a thin adapter over :mod:`runtime.check_cost_report`. Reading
and aggregation live there; the command owns only the command-name surface.

Dependency direction: ``_check_cost`` → ``_simple``,
``runtime.check_cost_report``. No imports from other sibling ``commands._*``
modules other than ``_simple``.
"""

from __future__ import annotations

from runtime.check_cost_report import aggregate_check_costs, render_check_cost_report
from runtime.commands._simple import handle_simple_command
from runtime.runtime import HostRuntime

__all__ = ["handle_check_cost_command"]


async def handle_check_cost_command(
    runtime: HostRuntime,
    stripped: str,
    message: str,
) -> str:
    """Handle ``/checkcosts`` (and bare ``checkcosts``) — read-only report."""

    from kernel.turn_hooks import TurnIdentity

    identity = TurnIdentity(
        workspace_id=runtime.session_plan.manifest.name,
        user_id=runtime.config.user_slug,
        user_slug=runtime.config.user_slug,
        surface_type=runtime.config.surface_type,
        surface_id=runtime.config.surface_id,
    )
    products = await runtime.services.code_change_artifact_store.list_owned(identity)
    report = aggregate_check_costs(products)
    return handle_simple_command(runtime, message, "checkcosts", render_check_cost_report(report))
