"""Unified turn-lifecycle action resolver.

This module owns the single decision function that the turn loop consults each
iteration to decide whether to *continue* working, *transition* to another
mode, *yield* (ask the user a question), or *finish* (produce final output and
end the turn cleanly).

It replaces the organically-grown collage of scattered guards in
``kernel.turn_runner`` (``stage_nudge_threshold``/``cap`` injection,
``budget_forces_final`` tool-stripping, ``forced_fork``/``forced_plan``
post-hoc synthesis, the hallucinated-transition nudge, and the
chain-incomplete nudge) with one pure function that returns a tagged
:class:`LifecycleAction`.

Design constraints (mirroring the codebase conventions):

- Pure: takes the turn state, the active workflow instance, open recovery
  records, the model router's decision, and the kernel settings; returns an
  action. No I/O, no mutation. The turn loop applies the action.
- Tag-blind and prose-blind: the resolver reads opaque mode ids and step ids
  from the instance/policy — it names no mode in code (``discuss`` only
  appears as a default yield target when the policy's ``fallback_mode`` and
  ``is_default_yield_target`` are empty, and even then it is a fallback the
  caller may override).
- No compat: this is the hard cutover from the guard collage to one resolver.
  The guard constants (``stage_nudge_threshold``, ``stage_nudge_cap``,
  ``per_step_max_iterations``, ``per_step_max_tool_calls``,
  ``forced_action_non_compliant_cap``, ``duplicate_hint_limit``,
  ``hint_cycle_min_len``, ``hint_override_limit``, ``max_handoffs_per_turn``)
  remain on ``kernel.config.Settings`` but their semantics flip from
  "force a silent final" to "force a :class:`YieldAction` or
  :class:`TransitionAction`". The loop's only true ceiling is
  ``max_tool_iterations``, which forces a yield rather than truncating.

See :doc:`/memories/session/plan` for the full design and the three-phase
cutover.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from kernel.models import (
    YieldAction,
    YieldPolicy,
    YieldRemediation,
    YieldRemediationAction,
)
from kernel.recovery import RECOVERY_APPROVAL_PENDING_ERROR

_log = logging.getLogger(__name__)

#: Consecutive tool errors that trigger the error-streak nudge (the model
#: is told to synthesize from successful calls and diagnose the failing one).
_ERROR_STREAK_NUDGE_THRESHOLD = 2

__all__ = [
    "ContinueAction",
    "FinishAction",
    "LifecycleAction",
    "LifecycleResolverSettings",
    "TransitionAction",
    "resolve_lifecycle_action",
]


# ── Action tagged union ────────────────────────────────────────────────────
#
# A lightweight tagged union (dataclass subclasses) instead of a Pydantic
# model: these are per-iteration loop control values, not serialized state.
# Pydantic is for durable contracts (YieldAction, WorkflowInstance, ...);
# loop control is a pure-Python sum type.


@dataclass(frozen=True, slots=True)
class ContinueAction:
    """Keep the tool loop running. Optionally carry a soft nudge for the model.

    ``nudge`` is a short, actionable hint appended to the lifecycle briefing
    (never an injected ``user`` message — that path is what made "ask"
    indistinguishable from "done"). Empty means no nudge; the model works
    normally. Non-empty nudges are rare and advisory (e.g. "consider yielding
    if blocked"), not corrective.
    """

    nudge: str = ""
    # Soft pre-exhaustion checkpoint metadata. The turn loop records
    # issuance here so the directive fires at most once per workflow
    # step; the fields are cleared on a genuine ``transition_stage``.
    stage_checkpoint_kind: str = ""
    stage_checkpoint_step: str = ""


@dataclass(frozen=True, slots=True)
class TransitionAction:
    """Hand off to another mode mid-turn.

    ``target_mode_id`` is the mode to route to. ``rationale`` is logged and
    surfaced in the lifecycle briefing so the model understands the handoff.
    ``forced`` is True when the harness synthesized this transition because the
    model refused to call ``transition_stage`` (the old forced-fork/forced-plan
    cases); False when the model called it explicitly.
    """

    target_mode_id: str
    rationale: str = ""
    forced: bool = False


@dataclass(frozen=True, slots=True)
class FinishAction:
    """Produce final output and end the turn cleanly.

    ``strip_tools`` is True when the harness should advertise no tools on the
    final completion (the old ``budget_exhausted`` path); False when the model
    voluntarily finished with tools still available. ``reason`` is logged.
    """

    strip_tools: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class PauseAction:
    """Operator-initiated freeze. Break the loop WITHOUT returning the prompt.

    The ``WorkflowPosition`` is
    preserved unchanged. The transport keeps the turn open; resume re-enters
    the same turn against the preserved position with a fresh iteration budget.

    Pause and stop produce the **identical** outcome — the only
    difference is whether the transport returns the prompt. If the terminal
    dies mid-pause, the user lands in the stop state (prompt returned). One
    durable substrate, two live-session presentations.

    Also the terminal action the cap paths (global iteration cap, per-step
    exhausted with no next step, resource-budget exhausted) produce instead of
    ``YieldAction`` — the operator did not ask a question, the kernel ran out
    of budget. Freeze instead of surfacing "How would you like me to proceed?".
    """

    reason: str = ""


@dataclass(frozen=True, slots=True)
class StopAction:
    """Operator-initiated stop. Same outcome as pause, prompt returned.

    The
    ``WorkflowPosition`` is preserved. The transport returns the prompt; the
    next message starts a fresh turn against the preserved position.
    """

    reason: str = ""


@dataclass(frozen=True, slots=True)
class TerminateAction:
    """Operator-initiated hard terminate. Workflow is killed.

    Mark the ``WorkflowPosition`` complete (clear ``current_step_id``)
    so the persisted state reflects the
    termination. The transport returns the prompt; the next message is a
    fresh turn with no active workflow.

    Also the terminal action the action-mode cap last resort produces instead
    of silently finishing — pausing would hang an action mode that cannot
    resume, so terminate is the honest answer.
    """

    reason: str = ""


# ``YieldAction`` (from kernel.models) is the fourth variant — reused directly
# so the loop-control union shares one type.


LifecycleAction = (
    ContinueAction
    | TransitionAction
    | YieldAction
    | FinishAction
    | PauseAction
    | StopAction
    | TerminateAction
)
"""The terminal/continuation actions the harness, the model, and the operator share.

- ``ContinueAction``: keep iterating (the model wants to call tools).
- ``TransitionAction``: hand off to another mode (the model called
  ``transition_stage``, or the resolver forced a handoff on budget/stall).
- ``YieldAction``: pause and ask the user a question (the model emitted
  ``yield``, or the resolver forced a yield on a recovery stall). Terminal —
  breaks the loop like ``FinishAction``.
- ``FinishAction``: produce final output and end the turn.
- ``PauseAction``: operator freeze — paused, no prompt returned.
- ``StopAction``: operator stop — same outcome as pause, prompt returned.
- ``TerminateAction``: operator terminate — terminated (audit
  only), workflow marked complete, prompt returned.
"""


# ── Resolver inputs ────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class LifecycleResolverSettings:
    """The settings thresholds the resolver consults, pre-extracted from
    ``kernel.config.Settings`` so the resolver stays pure and testable.

    Every field mirrors a ``kernel.config.Settings`` field and has no
    default here: the turn loop reads them once at turn start (or
    per-iteration for the hot few) and passes them in. The
    ``kernel.config.Settings`` defaults are the single source of truth;
    this dataclass holds no hardcoded values (no pack names, no numeric
    thresholds) so the resolver never second-guesses the configured
    settings. Tests construct it with explicit values for the branch
    under test.
    """

    max_tool_iterations: int
    per_step_max_iterations: int
    per_step_max_tool_calls: int
    # Soft pre-exhaustion checkpoint ratios (0 disables each). The
    # checkpoint fires once per workflow step when the step has consumed
    # this share of its per-step allowance, before the hard exhaustion
    # transition below it.
    stage_checkpoint_iteration_ratio: float
    stage_checkpoint_tool_call_ratio: float
    stage_nudge_threshold: int
    stage_nudge_cap: int
    # Unified forced-action enforcer cap (Phase 5): non-compliant tool
    # dispatches before the kernel synthesizes the expected fork/transition
    # call itself.
    forced_action_non_compliant_cap: int
    max_handoffs_per_turn: int
    # Write-rescue last-resort mode: when a write-contract mode is one
    # iteration away from the stuck-in-stage cap with no verified write,
    # force a transition to this mode so the turn ends productively.
    # The default lives on ``kernel.config.Settings.write_rescue_mode``
    # (defaulting to ``expounder``); set to ``""`` to disable.
    write_rescue_mode: str


@runtime_checkable
class _WorkflowPositionLike(Protocol):
    """Structural shape the resolver needs from a ``WorkflowPosition``.

    The resolver does not import ``kernel.workflow_position.WorkflowPosition``
    to avoid a circular dependency; it reads the three attributes it needs via
    duck typing. The real model satisfies this protocol.
    """

    current_step_id: str
    mode_id: str
    declared_steps: tuple[Any, ...]


@runtime_checkable
class _RecoveryRecordLike(Protocol):
    """Structural shape the resolver needs from a ``RecoveryRecord``.

    Must be satisfied by the real :class:`kernel.recovery.RecoveryRecord`
    — the turn runner passes real models from ``recovery_service.list_open``
    into the resolver, so any ghost attribute here silently disables the
    matching gate (the removed ``blocks_workflow`` field did exactly that
    after the checkpoint trim).
    """

    state: str
    retry_policy: str
    last_error: str
    target_id: str
    target_kind: str
    step_id: str


@runtime_checkable
class _RouterDecisionLike(Protocol):
    """Structural shape the resolver needs from a ``RouterDecision``."""

    finish: str
    transition_to: str


@dataclass(frozen=True, slots=True)
class _TurnStateView:
    """Read-only view of the per-turn counters the resolver consults.

    Mirrors the relevant fields on ``kernel.turn_phases._turn_state._TurnState``
    without importing that private module. The turn loop constructs this view
    from its state object each iteration.
    """

    iteration: int
    step_iteration: int
    step_tool_calls: int
    total_tool_calls: int
    turns_in_stage: int
    # ── Phase 4 extensions ───────────────────────────────────────────
    # Resource-budget exhaustion flag (computed by the loop's
    # ``_budget_forces_final()`` — the resolver stays pure and just reads
    # the boolean). True when TurnBudget tool-call / token / wall-time
    # limits are exceeded.
    budget_exhausted: bool = False
    # Unified forced-action enforcer view (Phase 5): a comma-joined
    # target string for a pending deterministic routing decision
    # (``fork:a,b`` for a fan-out, ``plan``/``search``/… for a single
    # handoff) plus the count of consecutive tool dispatches that were
    # not the expected tool. The enforcer itself runs in
    # ``turn_runner.py``'s tool-dispatch loop (it synthesizes the
    # ``fork``/``transition_stage`` call); these fields are carried for
    # diagnostic visibility only.
    forced_action_target: str = ""
    forced_action_non_compliant_dispatches: int = 0
    # True when the effective model is trusted (frontier / reasoning /
    # high structured_reliability) and is therefore exempt from the
    # forced-action enforcer in BOTH sites (dispatch loop and lifecycle
    # resolver). Carried here because the resolver is pure and only sees
    # this view, not the model. Must agree with the dispatch loop's
    # exemption check or the two enforcers desync (the 2026-10-28 bug:
    # trusted models exempt from the loop enforcer but not the resolver,
    # so the resolver force-transitioned them at cap=2).
    forced_action_exempt: bool = False
    # Handoff-loop backstop: total mid-turn mode handoffs this turn.
    handoff_count: int = 0
    # Soft pre-exhaustion checkpoint issuance, tracked structurally so it
    # fires at most once per workflow step and resets only on a genuine
    # ``transition_stage``. ``stage_checkpoint_step`` is the step id the
    # checkpoint was issued for; ``stage_checkpoint_kind`` names which
    # budget (``iteration`` / ``tool_calls``) tripped it, for the briefing.
    # Never inferred from model prose: a model that acknowledges the
    # checkpoint in text does not reset it.
    stage_checkpoint_step: str = ""
    stage_checkpoint_kind: str = ""
    # Operator-initiated terminal signal (Phase: pause/stop/terminate).
    # One of ``""``, ``"pause"``, ``"stop"``, ``"terminate"``. Empty means no
    # operator signal is pending; the resolver ignores it. Polled once per
    # iteration by the turn loop from ``TurnHooks.operator_signal``.
    operator_signal: str = ""
    # The previous iteration stopped at the token cap with visible prose and
    # no tool call, and the mode's yield policy allows resuming. (A repetition
    # circuit-breaker stop deliberately does not set this.) The resolver is
    # the pause site so the standard PauseAction / resume machinery handles
    # the resumability; clear it on pause before the continuation snapshot so
    # it does not refire on resume.
    token_cap_hit: bool = False
    # ── Write-rescue inputs (forced-transition-before-cap) ──────────
    # The set of action-tool ids the current mode declared (non-empty
    # means the mode has a write contract). When the turn is about to hit
    # the stuck-in-stage cap with no receipt for any of these, the
    # resolver forces a transition to a rescue mode (planned writer or
    # ``write_rescue_mode``) so the turn ends productively instead of
    # pausing on a hallucinated-success block.
    action_tool_ids: frozenset[str] = frozenset()
    # True when at least one ``EffectReceipt`` for ``action_tool_ids`` has
    # been recorded this turn. The resolver uses this to decide whether
    # the write-rescue transition is needed.
    has_write_receipt: bool = False
    # True when at least one read/execute ``EffectReceipt`` has been
    # recorded this turn. A read-only turn is honest work: the write
    # contract does not apply, so the write-rescue transition must not
    # fire (the 2026-08-27 cloudservers incident — a read-only VM listing
    # in a write-capable mode was rescued into a write mode).
    has_read_receipt: bool = False
    # ── Error-streak inputs (stage nudge enrichment) ────────────────
    # Count of trailing dispatches to the same tool that returned errors,
    # and the name of that tool. When the stage nudge fires and the turn
    # has a non-zero streak, the nudge text changes from the generic
    # "transition or yield" to "synthesize what you have, diagnose the
    # failure from the error, then transition or yield." This is NOT a
    # new nudge type — it is the same ContinueAction at the same
    # threshold, enriched with turn context so the model gets actionable
    # guidance instead of a generic prompt (the 2026-09-04 fetch_page
    # loop: 30 calls with 404/402, the generic nudge was ignored).
    consecutive_tool_errors: int = 0
    last_error_tool: str = ""


def _has_next_step(position: _WorkflowPositionLike | None) -> bool:
    """Return True when the position has a remaining step after the current one.

    Uses ``kernel.workflow_position.is_complete`` when available (the real
    model); falls back to a structural check (``declared_steps`` non-empty and
    ``current_step_id`` set) so the resolver stays import-light.
    """
    if position is None:
        return False
    try:
        from kernel.workflow_position import WorkflowPosition, is_complete

        if isinstance(position, WorkflowPosition):
            return not is_complete(position)
        return bool(position.declared_steps) and bool(position.current_step_id)
    except Exception as exc:  # pylint: disable=broad-except
        _log.debug("workflow_position.is_complete raised: %s", exc)
        return bool(position.declared_steps) and bool(position.current_step_id)


def _next_step_mode_id(position: _WorkflowPositionLike | None) -> str:
    """Return the mode id of the step following the current one, or "".

    Delegates to ``kernel.workflow_position.next_step_after_pointer`` — the
    single canonical front-aware next-step rule — so a step declared before
    the current pointer is never named (the naive first-remaining fallback
    routed backward to an abandoned early step when the pointer sat at the
    chain's tail — the 2026-10-30 backward-routing loop). Returns ""
    when there is no next step.
    """
    if position is None:
        return ""
    try:
        from kernel.workflow_position import next_step_after_pointer

        forward = next_step_after_pointer(position)
        return forward.mode_id if forward is not None else ""
    except Exception as exc:  # pylint: disable=broad-except
        _log.debug("workflow_position.remaining_steps raised: %s", exc)
        return ""


def _stalled_blocking_record(
    recovery_records: list[_RecoveryRecordLike] | None,
) -> _RecoveryRecordLike | None:
    """Return the first stalled record that blocks the workflow, or None.

    A record blocks when its state is ``stalled`` (open for operator), its
    ``retry_policy`` is ``confirm``, and its ``last_error`` is the
    approval-pending sentinel (``RECOVERY_APPROVAL_PENDING_ERROR``).

    Approval-pending stalls block because the effectful action still needs
    an operator decision (``/approve``/``/deny`` or a recovery command).
    Ordinary tool-failure stalls must NOT block: their error already flowed
    back to the model as a tool result, so the model can adapt — re-yielding
    on every turn would trap the user in a pre-model prompt loop (the
    2026-08-06 zombie-stall incident). The checkpoint trim removed the
    previous ``blocks_workflow`` field as write-only; this sentinel restores
    the same distinction without reintroducing the field.
    """
    if not recovery_records:
        return None
    for record in recovery_records:
        if (
            getattr(record, "state", "") == "stalled"
            and getattr(record, "retry_policy", "") == "confirm"
            and getattr(record, "last_error", "") == RECOVERY_APPROVAL_PENDING_ERROR
        ):
            return record
    return None


def _resolve_yield_target(
    policy: YieldPolicy,
    *,
    position: _WorkflowPositionLike | None,
    fallback_default: str = "discuss",
) -> str:
    """Resolve the mode id a yield should route to.

    Priority: the policy's ``fallback_mode`` (explicit per-mode override) →
    the position's next-step mode (yield-in-place to continue the chain) →
    a hardcoded ``discuss`` last resort (only when the policy opted out of
    inline asks via ``allowed: false`` and named no fallback).

    The ``fallback_default`` is the only place a mode id appears in this
    module; it is a last-resort default the caller may override and is not
    authored in code anywhere a pack could control. Packs own the routing via
    ``yield_policy.fallback_mode``; this default only fires when a pack shipped
    an action mode with ``allowed: false`` and no ``fallback_mode`` (a
    misconfiguration the catalog validator should catch, but we degrade
    gracefully).
    """
    if policy.fallback_mode:
        return policy.fallback_mode
    if not policy.allowed:
        # Action mode that forbids inline asks but named no fallback. Use the
        # position's next step if there is one (yield to continue the chain),
        # else the hardcoded default. This is a misconfiguration surface; the
        # validator should warn, but we never hang the turn.
        next_mode = _next_step_mode_id(position)
        return next_mode or fallback_default
    # Chat mode with inline asks allowed: yield in place (empty target means
    # the harness surfaces the question in the current mode).
    return ""


def _planned_writer_mode_id(position: _WorkflowPositionLike | None) -> str:
    """Return the mode id of the first remaining write step, or "".

    Scans ``declared_steps`` for the first step *after the current pointer*
    whose ``write_capability`` is set — front-aware, never naming a step
    declared before the pointer. This is the "planned writer" — the mode
    the plan expects to produce the durable artifact. The write-rescue
    transition targets this mode before falling back to
    ``settings.write_rescue_mode``. When no uncompleted step follows the
    pointer (pointer at the chain's tail), there is no planned writer to
    rescue into — the fallback mode takes over rather than routing
    backward to an abandoned earlier write step (the 2026-10-30
    backward-routing loop). Positions with no pointer or an off-plan
    pointer scan all remaining steps.
    """
    if position is None:
        return ""
    try:
        # ``str(...)`` converts the ``Any`` that ``getattr`` returns, so the
        # declared ``-> str`` return never actually returns Any.
        steps = tuple(getattr(position, "declared_steps", ()) or ())
        completed = set(getattr(position, "completed_steps", ()) or ())
        current = str(getattr(position, "current_step_id", "") or "")
        if current:
            current_index = next(
                (idx for idx, step in enumerate(steps) if step.step_id == current),
                None,
            )
            if current_index is not None:
                for step in steps[current_index + 1 :]:
                    if step.step_id not in completed and getattr(step, "write_capability", None):
                        return str(step.mode_id)
                return ""
        for step in steps:
            if step.step_id not in completed and getattr(step, "write_capability", None):
                return str(step.mode_id)
        return ""
    except Exception as exc:  # pylint: disable=broad-except
        _log.debug("planned_writer_mode_id raised: %s", exc)
        return ""


def _operator_signal_action(mode_id: str, op: str) -> LifecycleAction | None:
    """Resolve the operator signal (priority 0) when one is active.

    The operator is the highest authority: pause/stop/terminate override
    the router decision and every cap path. Pause and stop share one
    outcome; the difference is whether the transport returns the prompt.
    Terminate marks the workflow complete for audit/``/undo``.
    """
    if op == "pause":
        _log.info("lifecycle: operator pause request (mode=%s)", mode_id)
        return PauseAction(reason="operator pause")
    if op == "stop":
        _log.info("lifecycle: operator stop request (mode=%s)", mode_id)
        return StopAction(reason="operator stop")
    if op == "terminate":
        _log.info("lifecycle: operator terminate request (mode=%s)", mode_id)
        return TerminateAction(reason="operator terminate")
    return None


def _router_decision_action(
    mode_id: str,
    router_decision: _RouterDecisionLike | None,
) -> LifecycleAction | None:
    """Resolve the formal router decision (priority 1) when one exists.

    The router is the highest authority after the operator; it can see
    query semantics the harness cannot.
    """
    if router_decision is None:
        return None
    if getattr(router_decision, "finish", "").strip():
        _log.info(
            "lifecycle: router finish (mode=%s reason=%s)",
            mode_id,
            router_decision.finish.strip(),
        )
        return FinishAction(
            strip_tools=True,
            reason=f"router finish: {router_decision.finish.strip()}",
        )
    target = getattr(router_decision, "transition_to", "").strip()
    if target:
        _log.info("lifecycle: router transition (mode=%s target=%s)", mode_id, target)
        return TransitionAction(
            target_mode_id=target,
            rationale="router transition_to",
            forced=False,
        )
    return None


def _recovery_stall_action(
    *,
    mode_id: str,
    mode_yield_policy: YieldPolicy,
    workflow_position: _WorkflowPositionLike | None,
    recovery_records: list[_RecoveryRecordLike] | None,
) -> LifecycleAction | None:
    """Resolve the blocking recovery-stall yield (priority 2).

    A stalled ``RecoveryRecord`` with ``retry_policy="confirm"`` blocks the
    instance. Yield with the stall detail so the user can retry/skip.
    """
    blocking = _stalled_blocking_record(recovery_records)
    if blocking is None:
        return None
    _log.info(
        "lifecycle: recovery stall blocks workflow (mode=%s step=%s target=%s)",
        mode_id,
        blocking.step_id,
        blocking.target_id,
    )
    target = _resolve_yield_target(mode_yield_policy, position=workflow_position)
    detail = blocking.last_error or f"{blocking.target_kind} {blocking.target_id} stalled"
    # The resolver emits structured remediation (verbs + the work item id);
    # hosts render operator affordances from it — the runtime turns the verbs
    # into the installed pack command syntax at its delivery seam. The kernel
    # never embeds pack command vocabulary in prompts.
    remediation = _stall_remediation(blocking)
    question = (
        f"A previous step stalled and needs your input to continue. Stall: {detail}."
        if remediation is not None and remediation.actions
        else (
            f"A previous step stalled and needs your input to continue. "
            f"Stall: {detail}. Inspect the open work items or rephrase your request."
        )
    )
    return YieldAction(
        question=question,
        context=f"Recovery record blocks workflow step '{blocking.step_id}'.",
        target_mode_id=target,
        remediation=remediation,
    )


def _stall_remediation(
    blocking: _RecoveryRecordLike,
) -> YieldRemediation | None:
    """Build the structured remediation for one workflow-blocking stall.

    Verb selection mirrors the recovery pack's contract: every stall can be
    dismissed (skip/cancel) and inspected; retry is offered only when the
    record's policy is not ``never`` (a confirm-policy retry is surfaced as
    unsafe so the host asks before replaying — the effect may or may not
    have happened).
    """
    work_item_id = str(getattr(blocking, "work_item_id", "") or "")
    if not work_item_id:
        return None
    retry_policy = str(getattr(blocking, "retry_policy", "") or "")
    actions: list[YieldRemediationAction] = [
        YieldRemediationAction(verb="skip", target_id=work_item_id, safe=True),
        YieldRemediationAction(verb="cancel", target_id=work_item_id, safe=True),
        YieldRemediationAction(verb="inspect", target_id=work_item_id, safe=True),
    ]
    if retry_policy != "never":
        actions.append(
            YieldRemediationAction(
                verb="retry",
                target_id=work_item_id,
                safe=retry_policy == "safe",
            )
        )
    return YieldRemediation(actions=actions)


def handoff_cap_exceeded(handoff_count: int, max_handoffs_per_turn: int) -> bool:
    """The single handoff-cap predicate (F7).

    True once the turn's mid-turn handoff count exceeds the configured
    ``max_handoffs_per_turn``. The boundary is exclusive (``>``): a turn at
    exactly the cap may still hand off — the cap bounds the handoff AFTER
    the cap-th one, not the cap-th itself. Every consumer of the rule —
    the resolver's priority-2b backstop (``_handoff_loop_action``), the
    dispatch-time loop guard (``_track_handoff_and_guard_loops``), and the
    while-condition terminal-failure check (``_has_terminal_dispatch_failure``)
    — must call this predicate so the three sites cannot drift apart
    (e.g. one flipping to ``>=`` would desync the dispatch guard from the
    resolver and change which handoff gets blocked).
    """
    return handoff_count > max_handoffs_per_turn


def _handoff_loop_action(
    *,
    mode_id: str,
    state: _TurnStateView,
    settings: LifecycleResolverSettings,
) -> LifecycleAction | None:
    """Resolve the handoff-loop backstop finish (priority 2b).

    The ``handoff_count`` hard backstop prevents infinite routing-hint
    cycles when ``chain_satisfied`` attribution fails. Fires before the
    iteration cap so a tight handoff loop (A→B→A→B...) is caught early
    rather than burning the full iteration budget.
    """
    if not handoff_cap_exceeded(state.handoff_count, settings.max_handoffs_per_turn):
        return None
    _log.warning(
        "lifecycle: handoff loop guard exceeded (mode=%s handoffs=%d cap=%d)",
        mode_id,
        state.handoff_count,
        settings.max_handoffs_per_turn,
    )
    return FinishAction(
        strip_tools=True,
        reason=(
            f"handoff loop guard: {state.handoff_count} handoffs "
            f"(cap={settings.max_handoffs_per_turn})"
        ),
    )


def _forced_transition_action(
    *,
    state: _TurnStateView,
    settings: LifecycleResolverSettings,
) -> LifecycleAction | None:
    """Resolve the kernel-forced transition handoff (priority 2d).

    Bounds the pre-handoff token burn to roughly
    ``cap x per-iteration-tokens`` instead of the full iteration budget
    when the model refuses to call ``transition_stage`` for a hinted
    single-handoff target (``plan``, ``search``, ``remember`` …).
    Generalized 2026-08-07 from the plan-only enforcer so a weak model
    that refuses to call ``transition_stage`` for ANY next step is
    forced after the cap. The fork (multi-target) shape has no resolver
    guard — the dispatch-loop enforcer is the single synthesis site
    (Phase 5; the pre-Phase-5 fork guard here and the loop enforcer
    were dual paths for one decision).
    """
    if (
        not state.forced_action_target
        or state.forced_action_target.startswith("fork:")
        or state.forced_action_exempt
        or state.forced_action_non_compliant_dispatches < settings.forced_action_non_compliant_cap
    ):
        return None
    return TransitionAction(
        target_mode_id=state.forced_action_target,
        rationale=(
            "kernel-forced transition handoff: the model did not call "
            "transition_stage after the routing hint named a target."
        ),
        forced=True,
    )


def _write_rescue_action(
    *,
    mode_id: str,
    state: _TurnStateView,
    settings: LifecycleResolverSettings,
    workflow_position: _WorkflowPositionLike | None,
) -> LifecycleAction | None:
    """Resolve the write-rescue forced transition (priority 2e).

    When a write-contract mode hits the stuck-in-stage cap AND has
    produced no write receipt for its action tools, force a transition
    to the planned writer (the next remaining write step) or the
    configured rescue mode (``explainer``). This guarantees every turn
    ends productively: instead of pausing on a hallucinated-success
    block at the cap, the turn hands off to a mode whose only job is to
    expound the analysis so far into a durable artifact. Fires at
    ``stage_nudge_cap`` (the same point the cap would pause) so the
    pre-cap write-nudge (``write_deadline_margin``) gets its chance
    first — if the nudge fails to produce a write, the rescue takes
    over.
    """
    if not (
        settings.write_rescue_mode
        and state.action_tool_ids
        and not state.has_write_receipt
        and not state.has_read_receipt
        and state.turns_in_stage >= settings.stage_nudge_cap
    ):
        return None
    _rescue_target = _planned_writer_mode_id(workflow_position)
    if not _rescue_target:
        _rescue_target = settings.write_rescue_mode
    # Guard against a self-handoff: if the rescue target equals the
    # current mode (the planned writer IS this mode, or the fallback
    # rescue mode is the mode already running), synthesizing the
    # transition would reset ``turns_in_stage`` and re-fire this block
    # every iteration — a zero-token but unbounded self-handoff loop.
    # Fall through to the normal stuck-in-stage cap path (pause or
    # terminate) instead. See ``self-handoff-hint-loop-2026-08-11.md``:
    # the forced-transition enforcer will synthesize whatever the
    # resolver returns, so the resolver must refuse the no-op case.
    if not _rescue_target or _rescue_target == mode_id:
        return None
    return TransitionAction(
        target_mode_id=_rescue_target,
        rationale=(
            f"write-rescue: mode '{mode_id}' hit the stuck-in-stage "
            f"cap with no verified write for action tools "
            f"{sorted(state.action_tool_ids)}; forcing transition to "
            f"'{_rescue_target}' so the turn ends productively."
        ),
        forced=True,
    )


def _productive_action_in_progress(state: _TurnStateView) -> bool:
    """Return whether an action mode has already made verified progress.

    Action modes such as coding execution normally finish in place rather than
    calling ``transition_stage``. Once their declared action tool has produced
    a verified write receipt, the same-stage cap would mistake productive work
    for a routing loop; the outer whole-turn budgets remain the hard ceiling.
    """
    return bool(state.action_tool_ids and state.has_write_receipt)


def _cap_pause_or_terminate(
    *,
    mode_yield_policy: YieldPolicy,
    pause_reason: str,
    terminate_reason: str,
) -> LifecycleAction:
    """Build the cap-outcome action: pause when yields are allowed, else terminate.

    Caps pause, they do not yield. The operator did not ask a question;
    the kernel ran out of budget. Freeze the turn in place
    so the operator can resume for a fresh budget, or stop /
    terminate. The old "How would you like me to proceed?" question is
    gone — only model-emitted yields and recovery stalls surface a
    question. Action modes with no yield escape cannot resume a paused
    turn; terminate is the honest answer — mark the workflow done,
    return the prompt. The old silent truncate (FinishAction) is gone;
    the operator gets a real terminal state they can see.
    """
    if mode_yield_policy.allowed or mode_yield_policy.fallback_mode:
        return PauseAction(reason=pause_reason)
    return TerminateAction(reason=terminate_reason)


def _per_step_budget_action(
    *,
    state: _TurnStateView,
    settings: LifecycleResolverSettings,
    workflow_position: _WorkflowPositionLike | None,
) -> LifecycleAction | None:
    """Resolve the per-step budget exhausted transition (priority 4).

    The current workflow step consumed its ``per_step_max_iterations`` /
    ``per_step_max_tool_calls``. If there is a next step, force a
    ``TransitionAction`` to it (the old ``pending_planned_handoff`` synth).
    """
    step_budget_exhausted = (
        state.step_iteration > settings.per_step_max_iterations
        or state.step_tool_calls >= settings.per_step_max_tool_calls
    )
    has_next_step = workflow_position is not None and _has_next_step(workflow_position)
    if not (step_budget_exhausted and has_next_step):
        return None
    next_mode = _next_step_mode_id(workflow_position)
    if not next_mode:
        return None
    return TransitionAction(
        target_mode_id=next_mode,
        rationale=(
            f"per-step budget exhausted "
            f"(step_iteration={state.step_iteration}, "
            f"step_tool_calls={state.step_tool_calls})"
        ),
        forced=True,
    )


def _stuck_in_stage_nudge(
    *,
    mode_id: str,
    state: _TurnStateView,
) -> ContinueAction:
    """Build the soft stuck-in-stage threshold nudge (priority 6).

    Enriches the nudge with turn context so the model gets actionable
    guidance instead of a generic "transition or yield." This is NOT
    a new nudge type — same ContinueAction, same threshold, same
    transport. The text adapts based on what the turn has been doing:

    - **Error streak** (``consecutive_tool_errors >= 2``): the same
      tool has failed back-to-back. The model has evidence from
      successful calls and diagnostic signal from the error strings.
      Tell it to synthesize both — the findings AND the failure
      diagnosis — then advance (the 2026-09-04 fetch_page loop:
      30 calls with 404/402, the generic nudge was ignored because
      it didn't tell the model what to do with the errors).
    - **Read-only turn**: the turn has read receipts but no error
      streak. The model has evidence — tell it to synthesize and
      advance, not just "consider yielding."
    - **Default**: the generic nudge (empty completions, write
      stalls, etc.).
    """
    if state.consecutive_tool_errors >= _ERROR_STREAK_NUDGE_THRESHOLD and state.last_error_tool:
        return ContinueAction(
            nudge=(
                f"You have been in {mode_id} for {state.turns_in_stage} iterations "
                f"without advancing. Your last {state.consecutive_tool_errors} calls "
                f"to `{state.last_error_tool}` returned errors. Synthesize what you "
                f"have learned from the successful calls, diagnose why "
                f"`{state.last_error_tool}` is failing from the error text, then "
                f"call transition_stage to advance with your findings or call yield "
                f"to ask for help."
            )
        )
    if state.has_read_receipt:
        return ContinueAction(
            nudge=(
                f"You have been in {mode_id} for {state.turns_in_stage} iterations "
                f"without advancing. You have gathered evidence from read calls. "
                f"Synthesize your findings, then call transition_stage to advance "
                f"or call yield with a clarifying question."
            )
        )
    return ContinueAction(
        nudge=(
            f"You have been in {mode_id} for {state.turns_in_stage} iterations "
            f"without advancing. If you have enough evidence, call "
            f"transition_stage to advance. Otherwise, call yield with a "
            f"clarifying question."
        )
    )


def _resolve_priority_action(
    *,
    mode_id: str,
    state: _TurnStateView,
    mode_yield_policy: YieldPolicy,
    settings: LifecycleResolverSettings,
    router_decision: _RouterDecisionLike | None,
    workflow_position: _WorkflowPositionLike | None,
    recovery_records: list[_RecoveryRecordLike] | None,
) -> LifecycleAction | None:
    """Run the pre-cap priority resolvers (lifecycle sections 1 through 2e).

    Each resolver returns ``None`` when its gate does not apply; the first
    concrete action wins. Order: router decision, recovery stall,
    handoff-loop backstop, forced-transition enforcer, write-rescue.
    """
    _router_action = _router_decision_action(mode_id, router_decision)
    if _router_action is not None:
        return _router_action

    _stall_action = _recovery_stall_action(
        mode_id=mode_id,
        mode_yield_policy=mode_yield_policy,
        workflow_position=workflow_position,
        recovery_records=recovery_records,
    )
    if _stall_action is not None:
        return _stall_action

    _handoff_action = _handoff_loop_action(mode_id=mode_id, state=state, settings=settings)
    if _handoff_action is not None:
        return _handoff_action

    _forced_action = _forced_transition_action(state=state, settings=settings)
    if _forced_action is not None:
        return _forced_action

    return _write_rescue_action(
        mode_id=mode_id,
        state=state,
        settings=settings,
        workflow_position=workflow_position,
    )


def _stage_checkpoint_action(
    *,
    state: _TurnStateView,
    settings: LifecycleResolverSettings,
    workflow_position: _WorkflowPositionLike | None,
) -> LifecycleAction | None:
    """Resolve the soft pre-exhaustion checkpoint (priority 3c).

    Fires once per workflow step when the step has consumed the configured
    share of its per-step iteration or tool-call allowance — *before* the
    hard per-step exhaustion transition (priority 4) so a long stage
    converges on a durable artifact instead of being cut mid-flight with
    unpersisted work. The directive tells the model to stop exploratory
    reads, persist what it has, enumerate completed and remaining work,
    and hand off with that state (or yield a resumable question when the
    stage's required output does not exist yet).

    Deliberately NOT gated by ``_productive_action_in_progress``: a mode
    that already landed a verified write (e.g. ``coding_execute`` mid-way
    through a multi-commit plan) is exactly the one that must persist and
    hand off before exhaustion — the stuck-in-stage cap and nudge exempt
    such modes because they normally finish in place, but the checkpoint
    exists for the case where they cannot.

    Boundary: ``ceil(ratio * limit)`` iterations/calls. A ratio of 0.8 on
    a 75-iteration allowance fires at 60; on 150 tool calls at 120. A
    ratio of 0 disables that threshold. The step id keys the one-shot
    guard: issuance resets only on a genuine ``transition_stage``, never
    on model prose.
    """
    step_id = workflow_position.current_step_id if workflow_position is not None else ""
    if not step_id or state.stage_checkpoint_step == step_id:
        return None
    iteration_limit = settings.per_step_max_iterations
    tool_call_limit = settings.per_step_max_tool_calls
    # Pre-exhaustion only: once the hard per-step predicate is already
    # true, the honest outcome is the forced transition (priority 4), not
    # a checkpoint directive that would mask the exhaustion the operator
    # needs to see. The checkpoint exists to fire *before* that point.
    if state.step_iteration >= iteration_limit or state.step_tool_calls >= tool_call_limit:
        return None
    iteration_threshold = _checkpoint_threshold(
        settings.stage_checkpoint_iteration_ratio, iteration_limit
    )
    tool_call_threshold = _checkpoint_threshold(
        settings.stage_checkpoint_tool_call_ratio, tool_call_limit
    )
    kind = ""
    if iteration_threshold and state.step_iteration >= iteration_threshold:
        kind = "iteration"
    elif tool_call_threshold and state.step_tool_calls >= tool_call_threshold:
        kind = "tool_calls"
    if not kind:
        return None
    return ContinueAction(
        nudge=(
            f"Stage checkpoint ({kind} budget at "
            f"{state.step_iteration}/{iteration_limit} iterations, "
            f"{state.step_tool_calls}/{tool_call_limit} tool calls): stop "
            "exploratory reads now. Persist the current durable artifact or "
            "checkpoint immediately, enumerate completed and remaining "
            "acceptance items, then call transition_stage with that state "
            "when the stage's required output exists — otherwise call yield "
            "with a resumable checkpoint question. Do not begin another "
            "broad read or commit batch."
        ),
        stage_checkpoint_kind=kind,
        stage_checkpoint_step=step_id,
    )


def _checkpoint_threshold(ratio: float, limit: int) -> int:
    """Return the checkpoint threshold in whole units, 0 when disabled.

    ``ceil(ratio * limit)`` so the checkpoint fires at or before the hard
    cap for every ratio in (0, 1]: a 0.8 ratio on 75 fires at 60, and a
    1.0 ratio fires at the cap itself (the last pre-exhaustion iteration).
    A 0 ratio or a non-positive limit disables the threshold.
    """
    if ratio <= 0.0 or limit <= 0:
        return 0
    return max(1, math.ceil(ratio * limit))


def _resolve_cap_action(
    *,
    mode_id: str,
    state: _TurnStateView,
    mode_yield_policy: YieldPolicy,
    settings: LifecycleResolverSettings,
    workflow_position: _WorkflowPositionLike | None,
) -> LifecycleAction | None:
    """Run the cap-path resolvers (lifecycle sections 3, 3b, 3c, and 4).

    Order: token-cap pause, global iteration cap, resource-budget exhaustion,
    soft pre-exhaustion checkpoint, per-step budget exhaustion. Each returns
    ``None`` when its gate does not apply.
    """
    # ``getattr`` so resolver test doubles (_State in test_lifecycle_resolver)
    # that predate this field and do not define it keep working as False.
    if getattr(state, "token_cap_hit", False):
        return _cap_pause_or_terminate(
            mode_yield_policy=mode_yield_policy,
            pause_reason="token cap reached (partial completion retained)",
            terminate_reason=("token cap reached (action mode, no yield escape)"),
        )

    if state.iteration >= settings.max_tool_iterations:
        return _cap_pause_or_terminate(
            mode_yield_policy=mode_yield_policy,
            pause_reason=(f"iteration cap {settings.max_tool_iterations} reached"),
            terminate_reason=(
                f"iteration cap {settings.max_tool_iterations} (action mode, no yield escape)"
            ),
        )

    if state.budget_exhausted:
        return _cap_pause_or_terminate(
            mode_yield_policy=mode_yield_policy,
            pause_reason="turn budget exhausted (tool calls / tokens / wall time)",
            terminate_reason="turn budget exhausted (action mode, no yield escape)",
        )

    checkpoint = _stage_checkpoint_action(
        state=state,
        settings=settings,
        workflow_position=workflow_position,
    )
    if checkpoint is not None:
        return checkpoint

    return _per_step_budget_action(
        state=state,
        settings=settings,
        workflow_position=workflow_position,
    )


def resolve_lifecycle_action(
    *,
    state: _TurnStateView,
    mode_id: str,
    mode_yield_policy: YieldPolicy,
    settings: LifecycleResolverSettings,
    router_decision: _RouterDecisionLike | None = None,
    workflow_position: _WorkflowPositionLike | None = None,
    recovery_records: list[_RecoveryRecordLike] | None = None,
) -> LifecycleAction:
    """Decide the turn's next action for one iteration.

    Priority order (highest first):

    1. **Router decision** — the formal ``ModelRouter`` returned ``finish`` or
       ``transition_to``. The router is the highest authority; it can see
       query semantics the harness cannot.
    2. **Recovery stall blocks workflow** — a stalled ``RecoveryRecord`` with
       ``retry_policy="confirm"`` blocks the instance. Yield with the stall
       detail so the user can retry/skip. (Phase 3 wiring.)
    2b. **Handoff-loop backstop** — ``max_handoffs_per_turn`` exceeded. Finish
       to prevent infinite routing-hint cycles. (Phase 4.)
    2c. **Forced-fork enforcer** — the kernel has a deterministic ``fork:``
       target the model refused to call ``transition_stage`` for. After the
       cap of non-transition dispatches, force a ``TransitionAction``. (Phase 4.)
    2d. **Forced-plan enforcer** — mirrors forced-fork for the ``plan``
       routing-escalation target. (Phase 4.)
    3. **Global iteration cap** — ``max_tool_iterations`` is the only true
       ceiling. Hitting it forces a yield (not a silent final) so the user can
       redirect, unless the mode forbids yields (action mode), in which case
       we finish (the old truncate behavior, preserved as the last resort).
    3b. **Resource-budget exhaustion** — the ``TurnBudget`` (tool calls /
       tokens / wall time) is exhausted. Forces a yield (or finish for action
       modes). (Phase 4.)
    3c. **Soft pre-exhaustion checkpoint** — the current workflow step has
       consumed the configured share of its per-step iteration or tool-call
       allowance (``stage_checkpoint_iteration_ratio`` /
       ``stage_checkpoint_tool_call_ratio``). One ``ContinueAction`` per step
       with a checkpoint directive: persist the durable artifact, enumerate
       completed and remaining work, hand off with that state (or yield a
       resumable question). Deliberately not gated by productive-action
       progress: a mode that already landed a verified write is exactly the
       one that must persist and hand off before exhaustion.
    4. **Per-step budget exhausted** — the current workflow step consumed its
       ``per_step_max_iterations`` / ``per_step_max_tool_calls``. If there is a
       next step, force a ``TransitionAction`` to it (the old
       ``pending_planned_handoff`` synth); if not, yield (or finish for
       action modes).
    5. **Stuck-in-stage cap** — ``stage_nudge_cap`` iterations in the same
       stage/mode without a transition. Forces a yield (or finish for action
       modes). A productive action mode that already has a verified write
       receipt is exempt: it normally finishes in place, so the outer
       whole-turn budgets remain its ceiling. Other modes use
       ``turns_in_stage`` from this turn's per-step iteration counter, reset
       on every ``transition_stage`` and at the start of a new turn.
       Historical workflow turns do not consume this budget. This is the
       2026-07-30 "loop max guard 6" fix (yield, don't truncate) unified
       with the 2026-08-05 stuck-in-chat-mode guard.
    6. **Stuck-in-stage threshold** — ``stage_nudge_threshold`` iterations.
       Soft ``ContinueAction`` with a nudge ("consider yielding if blocked").
       The model keeps working; no force.
    7. **Default** — ``ContinueAction`` (no nudge). The model works normally.

    The resolver never injects a ``user`` message (that was the old collage's
    mistake — it made "ask" indistinguishable from "done"). Nudges are advisory
    strings carried on ``ContinueAction`` for the lifecycle briefing; forces
    are terminal ``YieldAction`` / ``TransitionAction`` / ``FinishAction`` /
    ``PauseAction`` / ``StopAction`` / ``TerminateAction``.
    """
    # ── 0. Operator signal (highest priority) ──────────────────────────
    _op_action = _operator_signal_action(mode_id, state.operator_signal)
    if _op_action is not None:
        return _op_action

    # ── 1–2e. Priority resolvers (router → stall → backstop → enforcers → rescue) ──
    priority_action = _resolve_priority_action(
        mode_id=mode_id,
        state=state,
        mode_yield_policy=mode_yield_policy,
        settings=settings,
        router_decision=router_decision,
        workflow_position=workflow_position,
        recovery_records=recovery_records,
    )
    if priority_action is not None:
        return priority_action

    # ── 3–4. Cap paths (iteration, resource budget, per-step budget) ──
    cap_action = _resolve_cap_action(
        mode_id=mode_id,
        state=state,
        mode_yield_policy=mode_yield_policy,
        settings=settings,
        workflow_position=workflow_position,
    )
    if cap_action is not None:
        return cap_action

    if state.turns_in_stage >= settings.stage_nudge_cap and not _productive_action_in_progress(
        state
    ):
        return _cap_pause_or_terminate(
            mode_yield_policy=mode_yield_policy,
            pause_reason=(f"stuck in {mode_id} for {state.turns_in_stage} iterations (cap)"),
            terminate_reason=(
                f"stuck in {mode_id} for {state.turns_in_stage} iterations "
                f"(action mode, no yield escape)"
            ),
        )

    # ── 6. Stuck-in-stage threshold (soft nudge) ────────────────────────
    if (
        state.turns_in_stage >= settings.stage_nudge_threshold
        and not _productive_action_in_progress(state)
    ):
        return _stuck_in_stage_nudge(mode_id=mode_id, state=state)

    # ── 7. Default: keep working ───────────────────────────────────────
    return ContinueAction()
