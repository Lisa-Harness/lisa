"""Kernel turn runner — the single model+tool loop.

This module provides `run_turn()` and `TurnHooks`, the core conversational turn
loop that executes one mode's pipeline: pre-turn operations, model completion
with tool dispatch, and post-turn side effects.
"""

from __future__ import annotations

__all__ = [
    # Public surface
    "ContextSeams",
    "StreamIdleTimeout",
    "StreamedCompletionAdapter",
    "TurnHooks",
    "TurnResult",
    # Satellite internals re-exported for the historical module namespace
    # (tests patch/mock these via ``kernel.turn_runner.<name>``).
    "_StubModelDef",
    "_aggregate_child_usage",
    "_arm_child_wall_budget",
    "_build_budget_briefing",
    "_build_recovery_identity",
    "_build_sub_turn_contract",
    "_child_wall_deadline_ms",
    "_coordinator_routing_hint",
    "_current_recovery_stage_id",
    "_default_assemble_system_prompt",
    "_default_assemble_user_context",
    "_default_delegate_fn",
    "_default_execute_operation",
    "_default_fork_fn",
    "_default_on_turn_complete",
    "_default_resolve_model",
    "_default_slice",
    "_extract_hint_target",
    "_extract_pre_turn_briefing",
    "_fire_slice",
    "_looks_like_continuation_query",
    "_noop_complete",
    "_plan_steps_to_workflow_steps",
    "_synthesized_call_missing_all_required",
    "approved_invocation_history",
    "execute_approved_invocation",
    "get_workflow_catalog",
    "run_turn",
]


import asyncio
import contextlib
import copy
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from functools import partial
from math import ceil
from types import SimpleNamespace
from typing import Any, Literal, NamedTuple, cast
from uuid import uuid4

from pydantic import BaseModel

from kernel import model_budgets
from kernel.approval import (
    ApprovalInvocation,
    ApprovalRequired,
    is_expired,
    render_approval_request,
)
from kernel.call_archive import (
    call_error_payload,
    continuation_snapshot,
    response_usage_snapshot,
)
from kernel.call_identity import (
    PRIMARY_ATTEMPT,
    STREAM_TOOL_FALLBACK_ATTEMPT,
    TRUNCATION_CONTINUATION_ATTEMPT,
    mint_call_id,
    mint_dispatch_id,
    mint_turn_id,
)
from kernel.capability_manifest import compile_capability_manifest
from kernel.config import settings as _kernel_settings
from kernel.context.request_budget import estimate_request_tokens, fit_request_context
from kernel.context.sub_turn_contract import (
    render_no_write_warning,
    render_read_loop_nudge,
    render_sub_turn_contract,
    render_sub_turn_midpoint_nudge,
)
from kernel.execution_policy import ExecutionPolicy, resolve_capability_invocation_limit
from kernel.history import split_pack_state
from kernel.ipsar_fsm import (
    get_mode_system_intro,
    get_routing_targets,
    get_workflow_catalog,
    is_routable_mode,
    run_mode_entry_operations,
    run_mode_pre_turn_operations,
)
from kernel.models import (
    CallLedger,
    CapabilityManifest,
    ConversationSurface,
    DelegationResult,
    DelegationSpec,
    ForkChildResult,
    ForkResult,
    ForkSpec,
    ForkTarget,
    MemoryScope,
    OperationExecutionContext,
    OperationResult,
    SurfaceContext,
    ToolExecutionContext,
    ToolResult,
    TurnBudget,
    YieldAction,
    YieldPolicy,
)
from kernel.operations.registry import (
    get_operation_catalog,
    mode_completion_effects,
)
from kernel.operations.structured_output import (
    REASONING_TAIL_CONTENT_SOURCE,
    completion_content,
    reasoning_tail_excerpt,
)
from kernel.provider_contracts import (
    CompletionRequest,
    ProviderGatewayError,
    RequestTokenCount,
    StreamedChunk,
    _aggregate_streamed_chunks,
)
from kernel.recovery import RecoveryRecord
from kernel.seams.host_adapter import build_callable_host
from kernel.seams.protocols import (
    GuardResult,
)
from kernel.slice import (
    SliceMode,
    SliceOutcome,
)
from kernel.system_segments import (
    N_HANDOFF_CONTEXT,
    N_ROUTING_HINT,
    SystemPromptSegments,
)
from kernel.telemetry import schedule_telemetry_publish
from kernel.token_usage import build_token_usage_event as _build_token_usage_event_fn
from kernel.token_usage import estimate_call_cost_usd as _estimate_call_cost_usd_fn
from kernel.token_usage import nullable_float as _nullable_float_fn
from kernel.token_usage import nullable_int as _nullable_int_fn
from kernel.token_usage import publish_token_usage as _publish_token_usage_fn
from kernel.tools.mcp_client import MCPToolPool, bare_tool_name
from kernel.tools.registry import execute_tool, get_tool_catalog
from kernel.tools.schema_translator import (
    is_truncated_tool_arguments,
    openai_tool_call_to_mcp,
)
from kernel.turn_continuation import TurnContinuation, capture_segments, capture_state
from kernel.turn_hooks import TaskCompletionEvidence, TaskCompletionRequest, TurnHooks, TurnIdentity
from kernel.turn_phases._compaction import (
    hard_ceiling_stop_reason,
    log_compaction_diagnostics,
    maybe_run_soft_epoch,
    should_spill_on_arrival,
    tool_dispatch_refusal,
)
from kernel.turn_phases._completion_contract import (
    AcceptTurn,
    BlockNoCheckedCommit,
    BlockNoVerifiedWrite,
    ChatReadFootnote,
    ChatSoftAccept,
    PreexistingFailureBlock,
    SurfaceProseWithFootnote,
    resolve_completion_contract,
)
from kernel.turn_phases._dispatch import (
    _track_consecutive_errors,
    dereference_ref_for_read,
    dispatch_capability,
    summarize_json_result,
)
from kernel.turn_phases._entry import build_plan_failure_recovery, execute_entry_phase
from kernel.turn_phases._fork import _build_minimal_context
from kernel.turn_phases._history import (
    approved_invocation_history,
    finalize_turn_history,
    maybe_run_supersession_epoch,
    record_dispatch_history,
)
from kernel.turn_phases._lifecycle import (
    ContinueAction as _ContinueAction,
)
from kernel.turn_phases._lifecycle import (
    FinishAction as _FinishAction,
)
from kernel.turn_phases._lifecycle import (
    LifecycleResolverSettings as _LRS,
)
from kernel.turn_phases._lifecycle import (
    PauseAction as _PauseAction,
)
from kernel.turn_phases._lifecycle import (
    StopAction as _StopAction,
)
from kernel.turn_phases._lifecycle import (
    TerminateAction as _TerminateAction,
)
from kernel.turn_phases._lifecycle import (
    TransitionAction as _TransitionAction,
)
from kernel.turn_phases._lifecycle import (
    _TurnStateView as _TSV,
)
from kernel.turn_phases._lifecycle import (
    handoff_cap_exceeded as _handoff_cap_exceeded,
)
from kernel.turn_phases._lifecycle import (
    resolve_lifecycle_action as _resolve_lifecycle,
)
from kernel.turn_phases._loop_control import (
    BreakIteration as _BreakIteration,
)
from kernel.turn_phases._loop_control import (
    ContinueIteration as _ContinueIteration,
)
from kernel.turn_phases._loop_control import (
    DispatchToolBatch as _DispatchToolBatch,
)
from kernel.turn_phases._loop_control import (
    LoopControl as _LoopControl,
)
from kernel.turn_phases._loop_control import (
    RefuseToolBatch as _RefuseToolBatch,
)
from kernel.turn_phases._loop_control import (
    StopLoop as _StopLoop,
)
from kernel.turn_phases._post_turn import (
    _extract_completion_usage,
    _to_tool_context,
    _validate_model_capabilities,
)
from kernel.turn_phases._routing import (
    RoutingContext,
    apply_routing,
    save_route_decision,
)
from kernel.turn_phases._routing_hint import (
    _PLAN_ESCALATION_HINT,
    _compute_capability_routing_hint,
    _compute_fork_targets,
    _detect_query_intents,
    _format_remaining_steps,
    emit_transition_hint,
)
from kernel.turn_phases._spill import maybe_spill_tool_result
from kernel.turn_phases._tool_schemas import (
    _TRANSITION_TOOL_NAME,
    _YIELD_TOOL_NAME,
    _rebuild_tool_schemas_for_mode,
    _tool_schema_name,
    build_tool_surface,
)
from kernel.turn_phases._turn_state import _TurnState, mcp_tool_caller

# ── Package satellites (split from the former single-file turn_runner) ────
# The engine imports these back so ``kernel.turn_runner`` keeps its historical
# module namespace: ``mock.patch("kernel.turn_runner.<name>")`` and
# ``from kernel.turn_runner import <name>`` both resolve.
from ._defaults import (
    _aggregate_child_usage,
    _arm_child_wall_budget,
    _build_recovery_identity,
    _child_wall_deadline_ms,
    _coordinator_routing_hint,
    _current_recovery_stage_id,
    _default_assemble_system_prompt,
    _default_assemble_user_context,
    _default_delegate_fn,
    _default_execute_operation,
    _default_fork_fn,
    _default_on_turn_complete,
    _default_resolve_model,
    _default_slice,
    _looks_like_continuation_query,
    _noop_complete,
)
from ._helpers import (
    _extract_pre_turn_briefing,
    _fire_slice,
    _plan_steps_to_workflow_steps,
    _StubModelDef,
)
from ._result import TurnResult
from ._seams import ContextSeams
from ._streaming import StreamedCompletionAdapter, StreamRepetitionGuard

# Logger for the intra-turn compaction breaker block inside
# ``_record_iteration_completion``: that function takes no ``log`` parameter.
_intra_turn_log = logging.getLogger(__name__)
logger = logging.getLogger(__name__)


def _rationale_label(tool_call_id: str) -> str:
    """Return the attribution label for a ``transition_stage`` rationale.

    See :func:`_rationale_is_model_supplied` for why the call id decides it.
    """
    return (
        "Rationale (model-supplied)"
        if _rationale_is_model_supplied(tool_call_id)
        else "Rationale (kernel-supplied)"
    )


def _rationale_is_model_supplied(tool_call_id: str) -> bool:
    """Return True when the rationale on this call came from the model.

    A ``transition_stage`` call reaches the dispatcher from two sources: the
    model, and the kernel itself (the forced-action enforcer and the
    plan-driven handoff both synthesize one). The dispatcher reads
    ``rationale`` back out of ``tool_arguments`` either way, so the string
    alone cannot say who composed it.

    The synthesized calls carry a kernel-chosen ``tool_call_id`` prefix. This
    is the single authority for that question: labelling the rationale
    "model-supplied" unconditionally misattributes the kernel's own sentences
    (e.g. "Kernel-forced transition handoff: 2 non-compliant dispatch(es)
    reached the cap ...") to the model, which is the same class of defect the
    label exists to prevent.
    """
    return not str(tool_call_id or "").startswith(_KERNEL_SYNTH_CALL_PREFIXES)


#: ``tool_call_id`` prefixes minted by kernel-synthesized ``transition_stage``
#: calls. Any other id came from the provider, i.e. the model.
_KERNEL_SYNTH_CALL_PREFIXES = (
    "forced_",
    "planned_handoff_",
)


#: Router-reported model reliability at (or above) which the forced-action
#: non-compliance cap is lifted (frontier/reasoning models self-correct).
_PLAN_MODEL_RELIABILITY_EXEMPT = 0.95

#: HTTP status the provider returns for quota/rate-limit refusals. Caught by
#: ``_iteration_completion_or_expiry`` for graceful finalization instead of
#: escaping ``run_turn`` and discarding the turn's receipts.
_QUOTA_STATUS_CODE = 429


def _valid_rehydrate_messages(prior: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep history messages, pairing every assistant tool call with its result."""
    answered = {
        m.get("tool_call_id") for m in prior if m.get("role") == "tool" and m.get("tool_call_id")
    }
    issued: set[Any] = set()
    valid: list[dict[str, Any]] = []
    for message in prior:
        role = message.get("role")
        if role == "assistant":
            calls = [c for c in message.get("tool_calls") or [] if c.get("id") in answered]
            if not calls and not message.get("content"):
                continue
            kept = {k: v for k, v in message.items() if k != "tool_calls"}
            if calls:
                kept["tool_calls"] = calls
                issued.update(c.get("id") for c in calls)
            valid.append(kept)
        elif role == "tool":
            if message.get("tool_call_id") in issued:
                valid.append(message)
        elif role == "user":
            valid.append(message)
    return valid


# ── Stalled-write rescue: announcement detection ───────────────────────────
# Prose that ANNOUNCES a write in future/present-continuous tense while the
# receipt ledger shows zero write attempts is the signature of the
# write-announcement loop (the 2026-09-02 incident: eight consecutive turns
# of "Writing both files now" with only read tool dispatches). The patterns
# are intentionally narrow — they must match commitment language, not
# discussion of writing in general — and are compiled once at import.
_STALLED_WRITE_PATTERNS = re.compile(
    r"(?:"
    r"\bwriting\s+(?:both\s+)?(?:the\s+)?(?:files?|scripts?|it|them|now)\b"
    r"|\b(?:i'?ll|i\s+will|let\s+me|i'm\s+going\s+to)\s+(?:now\s+)?"
    r"(?:write|create|save|generate|produce|build)\b"
    r"|\bwriting\s+(?:the\s+)?(?:\w+\s+)?(?:script|toolkit|cheat\s?sheet)s?\b"
    r"|\bno\s+more\s+stalling\b"
    r")",
    re.IGNORECASE,
)

# Narrated tool calls: a reasoning model that writes its tool call into
# ``reasoning_content`` in the provider's angle-tag markup instead of
# emitting it on the tool_calls channel (the 2026-12-06 turns 1435-1438
# regression: glm-5.3:cloud / kimi-k3.1-pro:cloud ended four turns with
# ``finish_reason='stop'``, empty content, empty tool_calls, and a complete
# tool-call argument sequence in the reasoning text — nothing dispatched,
# the turn ended on the reasoning-tail caveat). The markup is an ASCII
# opening tag, the tool name, then an argument-key tag. The tag texts are
# assembled from concatenated string literals so this source line cannot
# itself carry a live marker. The detector is deliberately gated on a
# name matching one of the tools offered this turn, so prose that merely
# mentions tools cannot trip it.
_NARRATED_TOOL_OPEN_TAG = "<" + "tool_" + "call" + ">"
_NARRATED_TOOL_ARG_TAG = "<" + "arg_" + "key" + ">"
_NARRATED_TOOL_CALL_RE = re.compile(
    re.escape(_NARRATED_TOOL_OPEN_TAG) + r"([a-zA-Z0-9_.-]+)" + re.escape(_NARRATED_TOOL_ARG_TAG)
)


def _narrated_tool_call_name(
    completion: Any,
    offered_tool_names: frozenset[str],
) -> str:
    """Return the offered tool a completion narrates in its reasoning, or "".

    The narrated-call shape (the 2026-12-06 turns 1435-1438 regression): the
    model produced no visible content and no tool calls, but its
    ``reasoning_content`` carries the provider's tool-call markup naming one
    of the tools offered this turn — the call exists, it just never reached
    the tool_calls channel. Returns the tool name when the completion
    matches that shape, ``""`` otherwise.
    """
    if not offered_tool_names:
        return ""
    content = getattr(completion, "content", "")
    if isinstance(content, str) and content.strip():
        return ""
    if getattr(completion, "tool_calls", None):
        return ""
    reasoning = getattr(completion, "reasoning_content", None) or getattr(
        completion, "reasoning", None
    )
    if not isinstance(reasoning, str) or not reasoning.strip():
        return ""
    for match in _NARRATED_TOOL_CALL_RE.finditer(reasoning):
        if match.group(1) in offered_tool_names:
            return match.group(1)
    return ""


def _offered_tool_names(tool_schemas: list[dict[str, Any]] | None) -> frozenset[str]:
    """Return the bare tool names from the turn's offered schema list."""
    names: list[str] = []
    for schema in tool_schemas or []:
        function = schema.get("function") if isinstance(schema, dict) else None
        name = str((function or {}).get("name") or "") if isinstance(function, dict) else ""
        if name:
            names.append(name)
    return frozenset(names)


def _narrated_tool_call_rescue_guidance(
    *,
    state: _TurnState,
    completion: Any,
    pending_yield: Any,
    mode_id: str,
    log: logging.Logger,
) -> str:
    """Return the one-shot re-issue directive for a narrated tool call, or "".

    The narrated-call shape (the 2026-12-06 turns 1435-1438 regression): a
    completion with no visible content and no tool calls whose reasoning
    carries the provider's tool-call markup naming an offered tool. The call
    was intended but never dispatched, so ending the turn on the reasoning
    caveat strands the work. This helper detects the shape, marks the turn's
    one-shot rescue flag, and returns the corrective directive the next
    iteration's briefing carries; ``""`` when the shape does not apply (a
    pending yield owns the iteration, the rescue already fired, or the
    reasoning narrates no offered tool).
    """
    if pending_yield is not None or state.narrated_tool_call_rescue_fired:
        return ""
    _narrated = _narrated_tool_call_name(completion, _offered_tool_names(state.tool_schemas))
    if not _narrated:
        return ""
    state.narrated_tool_call_rescue_fired = True
    log.warning(
        "model narrated a tool call inside its reasoning instead "
        "of emitting it (mode=%s, iteration=%d, tool=%s, "
        "finish_reason=%s); continuing one iteration with a "
        "re-issue directive",
        mode_id,
        state.iteration,
        _narrated,
        getattr(completion, "finish_reason", "unknown"),
    )
    return (
        "Your previous completion described a tool call "
        f"(`{_narrated}`) inside your reasoning instead of "
        "emitting it on the tool_calls channel, so it was never "
        "executed. Do not narrate tool calls. Re-issue the call "
        f"to `{_narrated}` now as a real tool call with the same "
        "arguments, or answer with your final findings."
    )


# ── Reasoning-aware completion budget ─────────────────────────────────────
# Some providers (Ollama) bill a reasoning model's chain-of-thought against
# the per-call ``max_tokens`` budget, so a small budget starves the visible
# answer or the tool-call payload: ``finish_reason=length`` with empty
# content, or truncated reasoning surfacing AS content (the 2026-09-02
# empty-turn and 2026-09-17 meta-analysis incidents). Reasoning-capable
# models therefore get the configured budget (default 16384, env-tunable
# via ``TURN_COMPLETION_MAX_TOKENS``); plain models keep the leaner legacy
# budget. The 2026-09-19 narration-loop incident raised the default from
# 8192: a single completion that must hold deliberation PLUS an
# artifact-sized write payload (expanded config + multi-KB script)
# still truncated mid-tool-call across three different models. Both
# turn-loop paths (streaming and non-streaming) now also rescue a
# ``finish_reason=length`` truncation with one 2x retry. OpenAI/Azure
# reasoning models (o-series, gpt-5+) count hidden reasoning against
# ``max_completion_tokens`` too, so discovery must flag them as reasoning;
# an unflagged gpt-5 deployment stays at 4096 and truncates.
# Bounded by the model's context window when known.
#
# The budget math, the reasoning-capability detection, the burnout
# predicate, and the retry-budget arithmetic live in
# ``kernel.model_budgets`` so the pack operations that call
# ``ctx.host.complete`` directly (notably the markdown forge) share the
# exact same policy. The names below are aliases kept so existing
# turn-runner call sites and tests read their historical shape.
_REASONING_CAPABILITY_MARKER = model_budgets._REASONING_CAPABILITY_MARKER

#: Legacy lean per-iteration completion budget for non-reasoning models.
#: Reasoning-capable models get ``settings.turn_completion_max_tokens``
#: (default 16384) instead; see ``_turn_completion_max_tokens``.
_LEGACY_TURN_COMPLETION_MAX_TOKENS = model_budgets._LEGACY_TURN_COMPLETION_MAX_TOKENS


def _turn_completion_max_tokens(model_def: Any) -> int:
    """Return the per-iteration completion budget for a model definition.

    Thin delegate: the reasoning-aware budget math lives in
    ``kernel.model_budgets`` so pack operation rescues (e.g. the markdown
    forge) agree with the turn-loop budget.
    """
    return model_budgets._turn_completion_max_tokens(model_def)


def _effective_completion_max_tokens(model_def: Any, *, mode_budget_tokens: int = 0) -> int:
    """Effective per-call completion budget after the mode's declaration.

    Thin delegate: BUDGET_SCOPES_RFC scope 2 precedence (min(mode, model,
    settings)) lives in ``kernel.model_budgets`` with the shared budget
    math.
    """
    return model_budgets._effective_completion_max_tokens(
        model_def, mode_budget_tokens=mode_budget_tokens
    )


def _fold_mode_turn_budget(turn_budget: TurnBudget | None, mode_config: Any) -> TurnBudget | None:
    """Fold the mode's declared turn completion rail into the effective budget.

    BUDGET_SCOPES_RFC scope 3. ``budget_forces_final`` already enforces a
    completion rail; what was missing was mode authority. A mode declaring
    ``turn_completion_budget_tokens`` arms the rail when the host supplied
    no budget, and tightens it (never loosens) when the host declared one.
    The mode's value is cumulative completion tokens across ALL calls of
    the turn — the runaway the per-call budgets cannot bound (the
    2026-10-06 turn: five per-call-sized dumps, 128k cumulative
    completion, still no verdict). Host-declared tool/total/wall limits
    are preserved verbatim; absent declaration (0) passes through
    unchanged.
    """
    mode_rail = int(getattr(mode_config, "turn_completion_budget_tokens", 0) or 0)
    if mode_rail <= 0:
        return turn_budget
    if turn_budget is None:
        return TurnBudget(
            max_tool_calls=0,
            max_total_tokens=0,
            max_completion_tokens=mode_rail,
            max_wall_ms=0,
        )
    host_rail = turn_budget.max_completion_tokens
    effective = min(host_rail, mode_rail) if host_rail else mode_rail
    if effective == host_rail:
        return turn_budget
    return turn_budget.model_copy(update={"max_completion_tokens": effective})


def _refresh_mode_capability_budget(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    turn_budget: TurnBudget | None,
    log: logging.Logger,
) -> None:
    """Apply the active mode's capability-call ceiling after a handoff.

    The host's session/global envelope remains the outer policy. A mode
    handoff may replace only the scoped capability-call ceiling, so a turn
    entering a low-budget persona does not carry that persona's limit into a
    downstream coding mode.
    """
    resolver = hooks.execution.resolve_capability_limit_for_mode
    if resolver is None or turn_budget is None:
        return
    limit = resolver(mode_id)
    if limit is None:
        return
    previous = turn_budget.max_tool_calls
    turn_budget.max_tool_calls = max(0, int(limit))
    state.max_tool_calls = turn_budget.max_tool_calls
    if previous != turn_budget.max_tool_calls:
        log.info(
            "mode capability budget refreshed (mode=%s previous=%d current=%d calls_used=%d)",
            mode_id,
            previous,
            turn_budget.max_tool_calls,
            state.total_tool_calls,
        )


def _synthesized_call_missing_all_required(
    tool_name: str,
    tool_arguments: dict[str, Any],
    *,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
) -> bool:
    """Return True when a *kernel-synthesized* call is missing every required
    parameter of its target tool/operation.

    The forced-action enforcer and the do-the-work backstop synthesize tool
    calls with empty (``{}``) arguments when the model returns no tool calls.
    For routing-only syntheses (``transition_stage``, ``fork``) that is
    correct — those tools take optional/derived args. For an action-tool
    synthesis (the write-contract backstop picking the mode's first action
    tool), empty args are a guaranteed validation failure: action tools
    require user-supplied parameters (``cs_apply_cloud_init`` needs 7). The
    dispatch raises a pydantic ``ValidationError``, the result is fed back to
    the model, and the backstop can re-arm and loop — burning iterations on a
    call that can never succeed because the kernel has no values to fill.

    This guard lets the synthesis sites detect that case and abort the turn
    with the model's prose instead of dispatching a guaranteed failure. A
    turn that routed into a write-contract mode the user never actually
    requested (the 2026-08-27 cloudservers misroute) should surface the
    model's answer, not fire a destructive action with empty params.

    Returns False when the tool is unknown (MCP-native tools have no kernel
    definition — let the normal dispatch path handle them), when the tool
    has no ``parameters_schema`` (no validation contract — dispatch), or
    when at least one required parameter is supplied.
    """
    bare = bare_tool_name(tool_name)
    definition = operation_catalog.get(tool_name) or tool_catalog.get(tool_name)
    if definition is None:
        definition = operation_catalog.get(bare) or tool_catalog.get(bare)
    if definition is None:
        return False
    schema = getattr(definition, "parameters_schema", None)
    if schema is None:
        return False
    model_fields = getattr(schema, "model_fields", None)
    if not model_fields:
        return False
    required_names = [
        field_name
        for field_name, model_field in model_fields.items()
        if getattr(model_field, "is_required", lambda: False)()
    ]
    if not required_names:
        return False
    supplied = {k for k, v in (tool_arguments or {}).items() if v is not None}
    return not any(name in supplied for name in required_names)


def _work_tool_accepts_empty_arguments(
    tool_name: str,
    *,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
) -> bool:
    bare = bare_tool_name(tool_name)
    definition = (
        operation_catalog.get(tool_name)
        or tool_catalog.get(tool_name)
        or operation_catalog.get(bare)
        or tool_catalog.get(bare)
    )
    schema = getattr(definition, "parameters_schema", None)
    return (
        isinstance(schema, type)
        and issubclass(schema, BaseModel)
        and not any(field.is_required() for field in schema.model_fields.values())
    )


#: Maximum characters of the operator-visible tool display label emitted in
#: the ``tool_dispatch`` stage payload. Long enough to read a command, short
#: enough that hosts don't need to truncate again for a one-line status.
_DISPLAY_LABEL_MAX = 80


def _resolve_tool_display_label(
    template: str,
    params: dict[str, Any],
) -> str:
    """Render a tool's ``display_template`` against the call parameters.

    Same tolerant ``format_map`` semantics as ``_format_read_abbreviation``:
    missing keys render as ``{key}`` instead of raising, so a template that
    references an absent optional parameter still produces a readable label.
    Any format error (or an empty template) returns an empty string so the
    host falls back to its own primary-argument preview. The label is
    newline-flattened and truncated to ``_DISPLAY_LABEL_MAX``.

    This is display-only: it surfaces on host progress UIs (CLI once mode,
    REPL transcript) and never enters the model's context.
    """
    if not template or not isinstance(template, str) or not template.strip():
        return ""

    class _MissingKeyDict(dict[str, Any]):
        def __missing__(self, key: str) -> str:
            return "{" + key + "}"

    try:
        rendered = template.format_map(_MissingKeyDict(dict(params or {})))
    except Exception:  # pylint: disable=broad-except
        return ""
    rendered = str(rendered).replace("\n", " ").strip()
    if len(rendered) > _DISPLAY_LABEL_MAX:
        return rendered[: _DISPLAY_LABEL_MAX - 1] + "…"
    return rendered


# Turn-runner guard caps live in ``kernel.config.Settings`` (fields
# ``max_tool_iterations`` / ``fork_child_max_tool_iterations`` /
# ``per_step_max_iterations`` / ``per_step_max_tool_calls`` /
# ``forced_action_non_compliant_cap`` /
# ``stage_nudge_threshold`` / ``stage_nudge_cap`` / ``max_handoffs_per_turn`` /
# ``duplicate_hint_limit`` / ``hint_cycle_min_len`` / ``hint_override_limit``)
# so hosts can tune them via env vars without editing kernel source. For
# the complete registry of invariants, provenance incidents, pinning tests,
# and scenario matrix cells, see ``docs/lessons/turn-loop-invariants.md``.
# ``_run_turn_inner`` reads them from the shared ``_kernel_settings``
# singleton and, for the few that are referenced multiple times per turn,
# binds a local alias once at the top of the loop.


def _extract_hint_target(hint_text: str) -> str:
    """Extract the ``target_stage_id`` value from a routing-hint string.

    Hint prose is pack-authored but the kernel emits the mechanical
    ``target_stage_id `<id>`` suffix itself (see
    ``_compute_capability_routing_hint``). This extracts that id so the
    hint-cycle guard can track the target sequence without parsing
    arbitrary prose. Returns ``""`` when no target is found (e.g. the
    generic fallback hint that lists multiple targets).
    """
    if not hint_text:
        return ""
    # The hint always ends with: target_stage_id `<id>`.
    marker = "target_stage_id `"
    idx = hint_text.rfind(marker)
    if idx < 0:
        return ""
    rest = hint_text[idx + len(marker) :]
    end = rest.find("`")
    if end < 0:
        return ""
    return rest[:end].strip()


def _model_forced_exempt(state: _TurnState) -> bool:
    """Return the trust-aware enforcer exemption for the active model.

    Frontier / reasoning / high-structured-reliability models are exempt
    from the forced-action enforcer. The resolver reads the same predicate
    via ``forced_action_exempt``; this helper keeps the telemetry rows and
    the two enforcement sites from drifting apart.
    """
    model = getattr(state, "effective_model", None)
    if model is None:
        return False
    return (
        str(getattr(model, "cost_tier", "") or "") == "frontier"
        or bool(getattr(model, "reasoning_model", False))
        or float(getattr(model, "structured_reliability", 0.0) or 0.0)
        >= _PLAN_MODEL_RELIABILITY_EXEMPT
    )


def _classify_routing_hint(hint_text: str) -> tuple[str, list[str]]:
    """Classify a computed routing hint into ``(hint_kind, targets)``.

    Pure prose classification over the kernel-emitted hint shapes (see
    ``_compute_capability_routing_hint``): planner escalation, fork
    fan-out, single/step handoff, or silence. Powers the
    ``routing.decision`` telemetry row — the durable "what did the model
    see, and what would the kernel force" record.

    - ``planner_escalation``: the fixed ``_PLAN_ESCALATION_HINT`` prose.
    - ``fork``: the "Call the `fork` operation with targets [...]" shape;
      targets are the bracketed mode-id list.
    - ``handoff``: any ``transition_stage`` directive; target is its
      ``target_stage_id`` (plan-driven, chained, producer-first, single,
      and partial-coverage hints all share this shape).
    - ``none``: empty hint (no gap, or a suppressed computation).
    """
    if not hint_text.strip():
        return "none", []
    if hint_text == _PLAN_ESCALATION_HINT:
        return "planner_escalation", [_extract_hint_target(hint_text)]
    # Fork fan-out: "Call the `fork` operation with targets [a, b] to fan
    # out in parallel."
    marker = "Call the `fork` operation with targets ["
    idx = hint_text.find(marker)
    if idx >= 0:
        rest = hint_text[idx + len(marker) :]
        end = rest.find("]")
        if end >= 0:
            targets = [t.strip() for t in rest[:end].split(",") if t.strip()]
            return "fork", targets
    # Any transition_stage directive (single handoff, chained step,
    # producer-first, partial coverage, plan-driven next step).
    target = _extract_hint_target(hint_text)
    if "transition_stage" in hint_text:
        return "handoff", [target] if target else []
    return "other", [target] if target else []


async def _publish_routing_decision(
    *,
    hooks: TurnHooks,
    state: _TurnState,
    mode_id: str,
    query: str,
    hint_text: str,
    suppressed: bool,
    forced_kind: str,
    forced_targets: list[str],
    forced_exempt: bool,
    log: logging.Logger,
) -> None:
    """Publish one ``routing.decision`` row (best-effort).

    Called at every hint-computation site (turn start, post-handoff
    recompute, and suppressed-suppression resumption) so ``decisions.jsonl``
    carries the full hint lifecycle: what the model was shown, whether the
    deterministic forced-action decision was armed for it, and whether the
    model's trust tier exempted it from the enforcer. Failures never break
    the turn (same posture as ``turn.decision``).

    ``suppressed`` marks a computation the guards dropped (override cap,
    duplicate, 2-cycle) so analysts can distinguish "no hint was needed"
    from "a hint existed and was withheld".
    """
    event_bus = hooks.context_seams.event_bus
    if event_bus is None:
        return
    hint_kind, hint_targets = _classify_routing_hint(hint_text)
    try:
        await event_bus.publish(
            "routing.decision",
            {
                "mode_id": mode_id,
                "query_preview": query[:120],
                "turn_index": hooks.identity.turn_index,
                "turn_id": hooks.identity.turn_id or None,
                "parent_turn_id": hooks.identity.parent_turn_id or None,
                "parent_dispatch_id": hooks.identity.parent_dispatch_id or None,
                "user_slug": hooks.identity.user_slug,
                "thread_store_slug": hooks.identity.thread_store_slug,
                "iteration": state.iteration,
                "turn": state.iteration,
                "hint_kind": hint_kind,
                "hint_targets": hint_targets,
                "hint_injected": bool(hint_text) and not suppressed,
                "hint_suppressed": suppressed,
                "forced_armed": bool(forced_kind),
                "forced_kind": forced_kind,
                "forced_targets": forced_targets,
                "forced_exempt": forced_exempt,
                "model_id": str(getattr(state.effective_model, "model_id", "") or ""),
                "model_cost_tier": str(getattr(state.effective_model, "cost_tier", "") or ""),
                "model_reasoning": bool(getattr(state.effective_model, "reasoning_model", False)),
                "model_structured_reliability": float(
                    getattr(state.effective_model, "structured_reliability", 0.0) or 0.0
                ),
            },
        )
    except Exception as _bus_exc:  # pylint: disable=broad-except
        log.debug("routing.decision telemetry publish failed: %s", _bus_exc)


def _build_budget_briefing(
    *,
    state: _TurnState,
    max_tool_iterations: int,
    per_step_max_iterations: int,
    per_step_max_tool_calls: int,
    stage_nudge_cap: int,
    tool_schemas: list[dict[str, Any]],
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    execution_policy: Any,
    budget_exhausted: bool,
    guidance: tuple[str, ...] = (),
) -> str:
    """Build compact lifecycle guidance for an append-only conversation message.

    The unified turn lifecycle replaces the old ``## Turn Budget`` block with a
    ``## Turn Lifecycle`` block that speaks the model's new vocabulary:
    ``continue`` / ``transition_stage`` / ``yield`` / ``finish``. Only
    **discrete, actionable** budgets are surfaced: iterations remaining,
    this step's iteration/tool-call sub-budget, and per-target call limits
    for tools that declare a non-zero ``max_calls_per_turn``. Continuous
    budgets (tokens, wall time) are deliberately omitted — the model cannot
    reliably convert "50k tokens left" into a concrete decision, and
    advertising a large token budget risks anchoring the model to *use* it.

    When ``budget_exhausted`` is True, the block tells the model the harness
    is about to yield (not "produce your answer now" — the old instruction
    that fought the yield). The model sees this on the iteration where the
    budget fires; the harness then breaks with a ``YieldAction`` regardless
    of what the model produces.

    The full contract (all per-target limits) is emitted initially.
    Later blocks are emitted only for changed actionable guidance or exhaustion,
    never merely to update counters in an earlier message.

    **Sub-turn contract** (fork / delegate children): when
    ``state.sub_turn_kind`` is set and ``state.action_tool_ids`` is
    non-empty, a ``## Sub-Turn Contract`` block is prepended to the
    briefing. It frames the iteration budget as a write-deadline and
    names the action tools the child must invoke to avoid a ``no_tools``
    abort — the 2026-08-03 incident: a fork child saw only ``iters: 49/50``
    and read-looped to the cap without ever writing. The contract is
    generic over ``sub_turn_kind`` so delegate (``"delegate"``) reuses the
    same seam without reworking the briefing.

    **Guidance lines** (Phase 7: one control channel): soft nudges — the
    resolver's ``ContinueAction.nudge``, the sub-turn midpoint write-nudge,
    and the persistent post-handoff chain-advance directive — ride this
    block as extra lines. The central briefing helper appends them using
    ``role: "user"`` only after complete tool batches.

    Returns an empty string when there is nothing actionable to report
    (e.g. unlimited everything, iteration 1 with no per-target limits, and
    no guidance lines).
    """
    lines: list[str] = []
    # ── Iteration / stage / per-step budgets ────────────────────────────
    # Uses the 1-indexed iteration counter so the model never guesses
    # whether "47/50" means "47 remaining" or "47 used": ``iteration: 3
    # of 50`` is unambiguously "I am on iteration 3 of a 50-iteration
    # budget." The previous ``remaining/total`` format (``iters: 47/50``)
    # was consistently misread as a progress bar during metaanalysis.
    remaining_iterations = max_tool_iterations - state.iteration
    lines.extend(
        _build_budget_count_lines(
            state=state,
            max_tool_iterations=max_tool_iterations,
            per_step_max_iterations=per_step_max_iterations,
            per_step_max_tool_calls=per_step_max_tool_calls,
            stage_nudge_cap=stage_nudge_cap,
        )
    )
    # ── Per-target call limits (only tools with a non-zero cap) ──
    # Resolve the effective per-turn cap for each advertised tool. Only
    # tools that declare a finite ``max_calls_per_turn`` (tightened by the
    # execution policy) are surfaced — unlimited tools add noise. On
    # iteration 1, emit the full contract; on later iterations, emit only
    # tools that are *partially consumed* (used > 0) so the block stays
    # super-brief. Entries state used/max semantics explicitly (F2).
    per_target_line = _build_per_target_call_limits(
        state=state,
        tool_schemas=tool_schemas,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
        execution_policy=execution_policy,
    )
    if per_target_line:
        lines.append(per_target_line)
    # ── Lifecycle state ──
    # When the harness is about to yield (budget exhausted, stuck-in-stage
    # cap, or recovery stall), tell the model the harness will ask the user —
    # NOT "produce your answer now" (the old instruction that fought the
    # yield). The model sees this on the iteration where the budget fires;
    # the harness then breaks with a YieldAction regardless of what the
    # model produces.
    if budget_exhausted:
        lines.append("YIELD: budget exhausted — harness will ask the user")
    # ── State ledger (R3: state is not history) ─────────────────────────
    # Deterministic lines built from effect receipts and the dispatch-time
    # ref capture — zero model tokens, O(work-done). Rendered every
    # iteration so the model never re-scans context to know what it has
    # done (writes landed/attempted) or which addresses it can re-expand.
    lines.extend(_build_state_ledger_lines(state=state))
    # ── Sub-turn contract (fork / delegate children) ──────────────────
    # A fork/delegate child whose mode declares action tools must be told
    # the budget is a write-deadline, not exploration room — and that
    # reads do not count toward completion. Without this the child sees
    # only ``iters: 49/50`` and read-loops to the cap (the 2026-08-03
    # incident). The contract is generic over ``sub_turn_kind`` so
    # delegate reuses the seam.
    sub_contract = _build_sub_turn_contract(
        state=state,
        remaining_iterations=remaining_iterations,
        budget_exhausted=budget_exhausted,
    )
    if not lines and not sub_contract and not guidance:
        return ""
    sections: list[str] = []
    if lines:
        sections.append(" · ".join(lines))
    # Guidance lines (Phase 7: one control channel) ride the same
    # lifecycle block so the per-iteration marker strip removes them with
    # the briefing — no second marker, no stale accumulation.
    sections.extend(line for line in guidance if line)
    lifecycle_block = "## Turn Lifecycle\n\n" + "\n\n".join(sections) if sections else ""
    if sub_contract and lifecycle_block:
        return sub_contract + "\n\n" + lifecycle_block
    if sub_contract:
        return sub_contract
    return lifecycle_block


#: Chars shown per ref in the ledger's ``refs held`` line — enough to
#: disambiguate (result refs share a hex prefix) without flooding the
#: briefing with 64-char ids.
_LEDGER_REF_ABBREV_CHARS = 12


def _build_state_ledger_lines(*, state: _TurnState) -> list[str]:
    """Build the deterministic receipts/refs lines for the lifecycle block.

    The state ledger (R3: state is not history): writes landed/attempted
    from effect receipts, and the addresses the turn holds from the
    dispatch-time ref capture. Rendered every iteration as generated text
    (zero model tokens, O(work-done)); omitted entirely when the turn has
    no receipts and no refs so early iterations stay byte-identical to
    the pre-ledger briefing.
    """
    lines: list[str] = []
    receipts = list(getattr(state, "effect_receipts", None) or [])
    write_receipts = [
        r for r in receipts if getattr(r, "effect", "") in ("write", "external_write")
    ]
    landed = [r for r in write_receipts if getattr(r, "artifact_id", "")]
    attempted: set[str] = {str(getattr(r, "capability_id", "")) for r in write_receipts}
    if write_receipts:
        lines.append(f"writes landed: {len(landed)}, attempted: {len(attempted)}")
    active_refs = set(getattr(state, "active_refs", None) or ())
    if active_refs:
        shown = sorted(active_refs)
        render = " · ".join(
            r[:_LEDGER_REF_ABBREV_CHARS] + "…" if len(r) > _LEDGER_REF_ABBREV_CHARS else r
            for r in shown
        )
        lines.append(f"refs held: {len(shown)} ({render}) [expand: thread_read_content]")
    return lines


def _build_budget_count_lines(
    *,
    state: _TurnState,
    max_tool_iterations: int,
    per_step_max_iterations: int,
    per_step_max_tool_calls: int,
    stage_nudge_cap: int,
) -> list[str]:
    """Build the iteration/stage/per-step count lines for the lifecycle block.

    Surfaces only discrete, actionable counts: the global iteration
    counter (1-indexed), the stage budget (the per-mode ceiling that
    actually fires — the global ``max_tool_iterations`` (300) is never
    reached in practice; the stage cap (default 10) is), and the per-step
    iteration/tool-call sub-budget (only when a WorkflowPosition is wired).
    The stage format is explicitly ``N completed with M remaining`` to
    prevent the completed/remaining confusion that the old ``N/M`` format
    caused. Every count line states its semantics explicitly (F2, 2026-10-14
    self-review): ``iteration: N of M`` is used/max, while the stage and
    per-step lines spell out ``remaining`` — bare positional ``N/M`` was
    consistently misread as a progress bar.
    """
    lines: list[str] = []
    if max_tool_iterations > 0 and state.iteration > 0:
        lines.append(f"iteration: {state.iteration} of {max_tool_iterations}")
    turns_in_stage = getattr(state, "turns_in_stage", 0) or 0
    if stage_nudge_cap > 0 and turns_in_stage > 0:
        stage_remaining = max(0, stage_nudge_cap - turns_in_stage)
        lines.append(f"stage budget: {turns_in_stage} completed with {stage_remaining} remaining")
    if per_step_max_iterations > 0 and state.step_iteration > 0:
        step_remaining = per_step_max_iterations - state.step_iteration
        lines.append(f"step: {step_remaining} of {per_step_max_iterations} iterations remaining")
    if per_step_max_tool_calls > 0 and state.step_tool_calls > 0:
        step_tc_remaining = per_step_max_tool_calls - state.step_tool_calls
        lines.append(f"step: {step_tc_remaining} of {per_step_max_tool_calls} calls remaining")
    return lines


def _build_per_target_call_limits(
    *,
    state: _TurnState,
    tool_schemas: list[dict[str, Any]],
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    execution_policy: Any,
) -> str:
    """Build the per-target call-limits line for the turn lifecycle block.

    Resolve the effective per-turn cap for each advertised tool. Only
    tools that declare a finite ``max_calls_per_turn`` (tightened by the
    execution policy) are surfaced — unlimited tools add noise. On
    iteration 1, emit the full contract; on later iterations, emit only
    tools that are *partially consumed* (used > 0) so the block stays
    super-brief. Each entry states used/max semantics explicitly —
    ``name N of M used`` (F2, 2026-10-14 self-review: the old
    ``name:remaining/max`` form was misread as used/max). Returns "" when
    no tool has a finite cap.
    """
    from kernel.capability import resolve_capability_for_turn_limit

    per_target_parts: list[str] = []
    for schema in tool_schemas:
        name = schema.get("function", {}).get("name", "")
        if name in (_TRANSITION_TOOL_NAME, _YIELD_TOOL_NAME) or not name:
            continue
        target_def = resolve_capability_for_turn_limit(
            name,
            operation_catalog=operation_catalog,
            tool_catalog=tool_catalog,
        )
        if target_def is None:
            continue
        authored = int(getattr(target_def, "max_calls_per_turn", 0) or 0)
        if authored <= 0:
            continue
        max_calls = resolve_capability_invocation_limit(execution_policy, name, authored)
        if max_calls <= 0:
            continue
        used = state.call_ledger_counts.get(name, 0) if hasattr(state, "call_ledger_counts") else 0
        # Iteration 1: emit the full contract (used=0 → "0 of M used").
        # Later iterations: emit only partially-consumed tools (used > 0).
        if state.iteration <= 1 or used > 0:
            per_target_parts.append(f"{name} {used} of {max_calls} used")
    if per_target_parts:
        return "calls: " + ", ".join(per_target_parts)
    return ""


def _build_sub_turn_contract(
    *,
    state: _TurnState,
    remaining_iterations: int,
    budget_exhausted: bool,
) -> str:
    """Build the ``## Sub-Turn Contract`` block for fork/delegate children.

    Returns an empty string when this is the parent turn, the mode has no
    action tools (read-only modes legitimately complete without writing),
    or the child already wrote (at least one action tool was called).

    The block names the action tools, frames the remaining iterations as a
    write-deadline, and previews the abort: if the budget exhausts without
    a write, the child's output is discarded as unverified. The framing
    adapts to ``sub_turn_kind`` — a fork child's output is discarded;
    a delegate child (planned) returns an honest ``no_tools`` status to
    its parent. The parent-turn case (``sub_turn_kind is None``) returns
    ``""`` so the parent briefing is unchanged.

    The framing prose, deadline sentence, and budget-exhausted tail are
    authored Markdown loaded through ``kernel.context.sub_turn_contract``
    (``prompts/sub_turn/{fork,delegate}_contract.md`` and
    ``prompts/sub_turn/budget_exhausted.md``). This function keeps only the
    ``sub_turn_kind`` discriminator, the action-tool set, and the
    ``str.format_map`` substitution glue — no model-facing prose lives here.
    """
    kind = getattr(state, "sub_turn_kind", None)
    if not kind:
        return ""
    action_ids = getattr(state, "action_tool_ids", None) or set()
    if not action_ids:
        return ""
    # Once the child has called at least one action tool, the success
    # criterion is met — drop the contract so it stops dominating the
    # prompt for the rest of the child's iterations.
    called: set[str] = getattr(state, "called_tool_names", set()) or set()
    if called & action_ids:
        return ""
    tools_list = ", ".join(sorted(action_ids))
    return render_sub_turn_contract(
        kind=kind,
        tools_list=tools_list,
        remaining_iterations=remaining_iterations,
        budget_exhausted=budget_exhausted,
    )


def _is_workflow_position_complete(position: Any) -> bool:
    """Return True when the workflow position has no remaining work.

    Thin wrapper around ``kernel.workflow_position.is_complete`` with
    graceful degradation: any exception or missing attribute returns
    ``True`` so the per-step cap falls through to the existing final
    completion rather than synthesizing a handoff to a step that may not
    exist.
    """
    try:
        from kernel.workflow_view import is_complete

        return bool(is_complete(position))
    except Exception as exc:  # pylint: disable=broad-except
        logger.debug("is_complete check raised (degrading to complete=True): %s", exc)
        return True


def _resolve_yield_policy(mode_config: Any, override: YieldPolicy | None = None) -> YieldPolicy:
    """Return the ``YieldPolicy`` for one mode, tolerating missing config.

    The policy is authored in ``_mode.md`` front matter and loaded onto
    ``WorkflowModeConfig.yield_policy`` by ``kernel.ipsar_fsm``. When the
    config or policy is absent (e.g. a minimal test fixture), return the
    default-empty policy (inline asks allowed, no fallback) so the turn
    degrades to the legacy "ask in place" behavior rather than crashing.

    ``override`` is an optional ``YieldPolicy`` supplied by the caller (the
    fork fan-out passes ``YieldPolicy(allowed=False)`` unconditionally so a
    fork child's ``yield`` tool surface and lifecycle resolution follow the
    no-ask invariant). When non-None, it takes precedence over the mode's
    authored policy — this is the single seam by which a fork child suppresses
    ``yield`` even when the foreground mode allows it.
    """
    if override is not None:
        return override
    if mode_config is None:
        return YieldPolicy()
    policy = getattr(mode_config, "yield_policy", None)
    if isinstance(policy, YieldPolicy):
        return policy
    return YieldPolicy()


def _promises_routing_contract(mode_config: Any) -> bool:
    """Return True when the mode declares ``entry_op_kind: routing``.

    The declaration governs *failure diagnosis only*: when a
    routing-declared entry op returns an empty ``target_stage_id``, the
    turn terminates with a deterministic recovery prompt and the model is
    marked unreliable for planning. The handoff itself is data-driven —
    any non-empty ``target_stage_id`` in an entry-op result is honored,
    declared or not. Work entry ops (the default; e.g. ``web_search``)
    return their own output shape and are never misread as failed
    planners (the 2026-08-06 ``plan → search`` stall). ``plan_workflow``
    is the sole routing implementor today; a future ``delegate`` op joins
    by declaring ``entry_op_kind: routing`` in its mode front matter — no
    kernel code change.
    """
    return getattr(mode_config, "entry_op_kind", "") == "routing"


def _active_position_resume_target(hooks: Any) -> str:
    """Return the next forward step's mode from an active position, or "".

    Origin-blind: reads the active ``WorkflowPosition`` (when wired) and,
    if it is non-complete, returns the first *forward* step after the
    pointer (``workflow_position.next_step_after_pointer`` — never the
    pointer itself and never a step declared before it). Used by the
    turn-start resume path (``_resume_in_flight_target``): a continuation
    query in the parked mode advances the chain to the next step rather
    than re-feeding the parked mode's entry op. Returns "" when no
    resumable position is active or the chain has no forward step, so the
    caller falls through to the normal path.
    """
    if hooks.workflow.workflow_position is None:
        return ""
    try:
        position = hooks.workflow.workflow_position()
    except Exception as exc:  # pylint: disable=broad-except
        logger.debug("hooks.workflow.workflow_position() raised in resume lookup: %s", exc)
        return ""
    if position is None:
        return ""
    if _is_workflow_position_complete(position):
        return ""
    from kernel.workflow_position import next_step_after_pointer

    step = next_step_after_pointer(position)
    return step.mode_id if step is not None else ""


def _active_position_resume_in_flight_target(hooks: Any) -> str:
    """Return the in-flight resume step's mode from an active position, or "".

    Distinct from ``_active_position_resume_target`` (turn-start advance
    semantics): a mid-turn handoff into the chain's originating mode (e.g.
    re-entering ``plan``) resumes the work *in flight* — the open step the
    pointer names — instead of re-running the entry op against a
    continuation/status query (the 2026-08-01 plan→markdown→learn→re-plan
    failure). Falls back to the forward rule when the pointer's step is
    complete. Returns "" when no resumable position is active.
    """
    if hooks.workflow.workflow_position is None:
        return ""
    try:
        position = hooks.workflow.workflow_position()
    except Exception as exc:  # pylint: disable=broad-except
        logger.debug("hooks.workflow.workflow_position() raised in resume lookup: %s", exc)
        return ""
    if position is None:
        return ""
    if _is_workflow_position_complete(position):
        return ""
    from kernel.workflow_position import resumed_step

    step = resumed_step(position)
    return step.mode_id if step is not None else ""


def _resume_in_flight_target(
    *,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
) -> str:
    """Return the resume target when a continuation query resumes a plan.

    The resume-in-flight detector: when the user replies with a bare
    imperative ("proceed", "continue", "go ahead") while parked on a
    work entry-op mode (e.g. ``search`` after a model-driven handoff),
    the literal phrase must NOT be fed to that mode's entry op — it has
    no search/research intent and would be sent to the backend as the
    query (the 2026-08-08 ``proceed`` → Brave ``q=proceed+meaning``
    incident). Instead, the active ``WorkflowPosition`` is the source
    of truth: return its next remaining step's ``mode_id`` so Phase 1
    can skip the entry op and let the coordinator routing hint drive the
    handoff to the next planned step.

    Returns "" when the query is not a continuation phrase, no position
    is active, the position is complete, or the next step's mode equals
    the current mode (the parked step still owns this turn — the entry
    op should run for it). Callers fall through to the normal entry-op
    path on "".
    """
    if not _looks_like_continuation_query(query):
        return ""
    target = _active_position_resume_target(hooks)
    if not target or target == mode_id:
        return ""
    return target


# ── Core turn runner ────────────────────────────────────────────────────────


def _scale_iteration_ceiling(
    *,
    hooks: TurnHooks,
    max_tool_iterations: int,
    per_step_max_iterations: int,
    execution_policy: ExecutionPolicy | None,
    log: logging.Logger,
) -> int:
    """Scale the global iteration ceiling to the active workflow position.

    When a workflow position with N declared steps is active, scale the
    global iteration ceiling to N × per_step_max_iterations so each step
    gets its full sub-budget without starving later steps. Only scales
    *up* — the base default covers ad-hoc single turns that may burn
    iterations on read-only exploration. A 5-step plan with per_step=75
    gets 375 total iterations instead of the flat 300 ceiling. The
    execution policy may further tighten this via ``min()``.
    """
    if hooks.workflow.workflow_position is not None:
        try:
            _ratio_pos = hooks.workflow.workflow_position()
        except Exception:  # pylint: disable=broad-except
            _ratio_pos = None
        if _ratio_pos is not None:
            _declared = getattr(_ratio_pos, "declared_steps", ())
            if _declared:
                _step_count = max(1, len(_declared))
                _scaled = _step_count * per_step_max_iterations
                max_tool_iterations = max(max_tool_iterations, _scaled)
                log.debug(
                    "ratio cap: %d steps × %d per_step = %d global (base=%d)",
                    _step_count,
                    per_step_max_iterations,
                    max_tool_iterations,
                    _kernel_settings.max_tool_iterations,
                )

    if execution_policy is not None and execution_policy.max_model_calls is not None:
        max_tool_iterations = min(max_tool_iterations, execution_policy.max_model_calls)
    return max_tool_iterations


async def _validate_turn_continuation(saved: TurnContinuation, hooks: TurnHooks) -> None:
    if not saved.identity.same_turn(hooks.identity):
        raise ValueError(
            "Continuation belongs to a different turn identity or session plan "
            f"(saved digest {saved.identity.session_plan_digest[:12] or 'none'}"
            f" != live digest {hooks.identity.session_plan_digest[:12] or 'none'})."
        )
    if not saved.requires_approval:
        return
    service = hooks.services.approval_service
    record = await service.get(saved.approval_request_id) if service else None
    if record is None or record.state != "approved" or is_expired(record.invocation):
        raise ValueError("Turn continuation requires an unexpired, unconsumed approval.")


async def run_turn(
    *,
    mode_id: str,
    query: str,
    hooks: TurnHooks,
    max_tool_iterations: int | None = None,
    per_step_max_iterations: int | None = None,
    per_step_max_tool_calls: int | None = None,
    preferred_model_id: str | None = None,
    turn_budget: TurnBudget | None = None,
    execution_policy: ExecutionPolicy | None = None,
    logger_override: logging.Logger | None = None,
    suppress_routing_hint: bool = False,
    yield_policy_override: YieldPolicy | None = None,
    sub_turn_kind: str | None = None,
    delegate_depth: int = 0,
    stage_id_override: str | None = None,
    continuation: TurnContinuation | None = None,
) -> TurnResult:
    """Execute one conversational turn with the full model+tool loop.

    ``suppress_routing_hint`` is set by the fork fan-out so child turns do
    not recompute and inject their own routing hints. A fork child already
    runs in its target mode by design; a hint telling it to hand off again
    creates a loop (the child sees the original multi-intent query, detects
    intents its mode doesn't satisfy, and is told to re-route — which a
    weak/strict model turns into an invalid-content 500). Fork children
    must run their mode to completion without re-routing.

    ``yield_policy_override`` is set by the fork fan-out to
    ``YieldPolicy(allowed=False)`` so a fork child's ``yield`` tool surface
    and lifecycle resolution enforce the no-ask invariant. A fork child runs
    with no interactive channel — the user cannot answer a mid-turn question
    — so the ``yield`` tool is never advertised to the child. A mode that
    declares ``fork_allowed: true`` commits to completing or failing without
    asking.

    ``sub_turn_kind`` is set by the fork fan-out (``"fork"``) and, once the
    delegate operation lands, by ``_default_delegate_fn`` (``"delegate"``).
    ``None`` for the parent turn. When set, the budget briefing emits a
    ``## Sub-Turn Contract`` block that frames the iteration budget as a
    write-deadline and names the action tools the child must invoke to
    avoid a ``no_tools`` abort, and the turn loop injects a one-shot
    midpoint write-nudge (see ``_build_sub_turn_contract`` and the
    midpoint nudge in ``_run_turn_inner``). The action-tool set is
    resolved from the mode's declared completion effects via
    ``mode_completion_effects`` (shared with the child-turn classifier).

    This is the single turn loop shared by lightweight hosts and the production app.
    Both call the same function — they differ only in which `TurnHooks` they
    provide.

    Phases:
    1. **PRE-TURN**: Resolve mode config, run pre-turn/entry operations,
       assemble system prompt and user context, recall memory snippet.
    2. **TOOL LOOP**: Call hooks.models.complete → dispatch MCP tool calls via
       MCPToolPool → feed results back → repeat until the model returns
       content without tools or max_tool_iterations is reached.
    3. **POST-TURN**: Call hooks.lifecycle.on_turn_complete.

    Args:
        mode_id: The route mode string (e.g. 'default', 'discuss', 'search').
        query: The user's message text after command-prefix stripping.
        hooks: Extension-point callbacks provided by the host.
        max_tool_iterations: Maximum number of tool-calling loop iterations.
            When ``None`` (the default), reads ``kernel.config.Settings.max_tool_iterations``
            (env var ``MAX_TOOL_ITERATIONS``, default 15). The execution
            policy may further tighten this via ``min()``.
        preferred_model_id: Optional per-turn model alias override supplied by
            the host when routing needs an explicit model designation
            (e.g. ``"discuss"`` for /discuss routing).
        turn_budget: Optional whole-turn resource budget. When set, the loop
            tracks tool calls, tokens, and wall time against the budget and
            forces a final no-tools completion when any limit is reached.
            When None, only ``max_tool_iterations`` bounds the loop (the
            historical behavior). The budget is the "ratio" knob: the host
            expresses the mix of inference and compute as one envelope.
        execution_policy: Optional host-resolved execution policy. In this
            migration phase, it is adapted to legacy knobs by tightening
            ``max_tool_iterations`` and populating an equivalent
            ``TurnBudget`` when one is not explicitly provided.
        logger_override: Optional logger for test capture.

    Returns:
        TurnResult with the final response text and loop statistics.

    Raises:
        NotImplementedError: If hooks.models.complete is None.
    """
    _log = logger_override or logger
    if continuation is not None:
        await _validate_turn_continuation(continuation, hooks)
        mode_id, query = continuation.mode_id, continuation.query
        preferred_model_id = continuation.preferred_model_id
        max_tool_iterations = continuation.max_iterations
        per_step_max_iterations = continuation.per_step_max_iterations
        per_step_max_tool_calls = continuation.per_step_max_tool_calls
        turn_budget = continuation.turn_budget
        execution_policy = continuation.execution_policy
        suppress_routing_hint = continuation.suppress_routing_hint
        delegate_depth = continuation.delegate_depth

    if max_tool_iterations is None:
        max_tool_iterations = _kernel_settings.max_tool_iterations
    if per_step_max_iterations is None:
        per_step_max_iterations = _kernel_settings.per_step_max_iterations
    if per_step_max_tool_calls is None:
        per_step_max_tool_calls = _kernel_settings.per_step_max_tool_calls

    # ── Ratio-based iteration cap scaling ────────────────────────────
    # When a workflow position with N declared steps is active, scale the
    # global iteration ceiling to N × per_step_max_iterations so each step
    # gets its full sub-budget without starving later steps (see
    # ``_scale_iteration_ceiling``).
    max_tool_iterations = _scale_iteration_ceiling(
        hooks=hooks,
        max_tool_iterations=max_tool_iterations,
        per_step_max_iterations=per_step_max_iterations,
        execution_policy=execution_policy,
        log=_log,
    )

    if execution_policy is not None and turn_budget is None:
        turn_budget = TurnBudget(
            max_tool_calls=execution_policy.max_capability_calls or 0,
            max_total_tokens=execution_policy.max_total_tokens or 0,
            max_completion_tokens=execution_policy.max_completion_tokens or 0,
            max_wall_ms=execution_policy.max_wall_ms or 0,
        )

    mode_config = get_workflow_catalog().get(mode_id)

    # Mode-authored turn rail (BUDGET_SCOPES_RFC scope 3): fold the
    # mode's declared cumulative completion budget into the effective
    # TurnBudget — arms the rail when the host supplied none, tightens
    # when the host declared one (host tool/total/wall limits preserved).
    turn_budget = _fold_mode_turn_budget(turn_budget, mode_config)

    if not sub_turn_kind and delegate_depth == 0 and hooks.services.recovery_service is not None:
        try:
            await hooks.services.recovery_service.mark_running_indeterminate(
                _build_recovery_identity(hooks)
            )
        except Exception as exc:  # pylint: disable=broad-except
            _log.warning("recovery startup reconciliation failed: %s", exc)

    # Resolve hook callables with defaults
    resolve_model = hooks.models.resolve_model or _default_resolve_model
    complete = hooks.models.complete or _noop_complete
    assemble_system = hooks.context.assemble_system_prompt or _default_assemble_system_prompt
    assemble_user = hooks.context.assemble_user_context or _default_assemble_user_context
    exec_op = hooks.operations.execute_operation or _default_execute_operation
    on_complete = hooks.lifecycle.on_turn_complete or _default_on_turn_complete

    # ── MCP tool pool ──────────────────────────────────────────────────
    # The kernel speaks MCP tool schema internally. Tool discovery and
    # dispatch go through MCPToolPool; provider-specific schemas are
    # translated at the provider edge by schema_translator.
    #
    # When the host provides a long-lived warm pool (``hooks.tools.mcp_tool_pool``),
    # reuse it across turns without spawning/tearing down subprocesses per
    # turn. The host owns that pool's lifecycle (start at init, aclose at
    # exit). Otherwise fall back to a per-turn pool built from
    # ``hooks.tools.mcp_tool_servers`` (cold servers only when a warm pool is
    # present, or all servers when no warm pool is set).
    host_pool = hooks.tools.mcp_tool_pool
    if host_pool is not None:
        return await _run_turn_with_approval(
            mode_id=mode_id,
            query=query,
            hooks=hooks,
            pool=host_pool,
            resolve_model=resolve_model,
            complete=complete,
            assemble_system=assemble_system,
            assemble_user=assemble_user,
            exec_op=exec_op,
            on_complete=on_complete,
            mode_config=mode_config,
            max_tool_iterations=max_tool_iterations,
            per_step_max_iterations=per_step_max_iterations,
            per_step_max_tool_calls=per_step_max_tool_calls,
            preferred_model_id=preferred_model_id,
            turn_budget=turn_budget,
            execution_policy=execution_policy,
            logger_override=logger_override,
            suppress_routing_hint=suppress_routing_hint,
            yield_policy_override=yield_policy_override,
            sub_turn_kind=sub_turn_kind,
            delegate_depth=delegate_depth,
            stage_id_override=stage_id_override,
            continuation=continuation,
        )
    pool = MCPToolPool(hooks.tools.mcp_tool_servers)
    await pool.start()
    try:
        return await _run_turn_with_approval(
            mode_id=mode_id,
            query=query,
            hooks=hooks,
            pool=pool,
            resolve_model=resolve_model,
            complete=complete,
            assemble_system=assemble_system,
            assemble_user=assemble_user,
            exec_op=exec_op,
            on_complete=on_complete,
            mode_config=mode_config,
            max_tool_iterations=max_tool_iterations,
            per_step_max_iterations=per_step_max_iterations,
            per_step_max_tool_calls=per_step_max_tool_calls,
            preferred_model_id=preferred_model_id,
            turn_budget=turn_budget,
            execution_policy=execution_policy,
            logger_override=logger_override,
            suppress_routing_hint=suppress_routing_hint,
            sub_turn_kind=sub_turn_kind,
            delegate_depth=delegate_depth,
            stage_id_override=stage_id_override,
            continuation=continuation,
        )
    finally:
        await pool.aclose()


async def _run_turn_with_approval(
    *,
    mode_id: str,
    query: str,
    hooks: TurnHooks,
    pool: MCPToolPool,
    resolve_model: Callable[[str], Any],
    complete: Callable[..., Awaitable[Any]],
    assemble_system: Callable[[str, str | None], str],
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    exec_op: Callable[..., Awaitable[OperationResult]],
    on_complete: Callable[[str, str, str, list[dict[str, Any]], list[Any]], Awaitable[None]],
    mode_config: Any,
    max_tool_iterations: int,
    per_step_max_iterations: int,
    per_step_max_tool_calls: int,
    preferred_model_id: str | None,
    turn_budget: TurnBudget | None,
    execution_policy: ExecutionPolicy | None,
    logger_override: logging.Logger | None,
    suppress_routing_hint: bool = False,
    yield_policy_override: YieldPolicy | None = None,
    sub_turn_kind: str | None = None,
    delegate_depth: int = 0,
    stage_id_override: str | None = None,
    continuation: TurnContinuation | None = None,
) -> TurnResult:
    """Convert an approval interruption into a host-renderable turn result."""

    capture: list[Any] = []
    try:
        result = await _run_turn_inner(
            mode_id=mode_id,
            query=query,
            hooks=hooks,
            pool=pool,
            resolve_model=resolve_model,
            complete=complete,
            assemble_system=assemble_system,
            assemble_user=assemble_user,
            exec_op=exec_op,
            on_complete=on_complete,
            mode_config=mode_config,
            max_tool_iterations=max_tool_iterations,
            per_step_max_iterations=per_step_max_iterations,
            per_step_max_tool_calls=per_step_max_tool_calls,
            preferred_model_id=preferred_model_id,
            turn_budget=turn_budget,
            execution_policy=execution_policy,
            logger_override=logger_override,
            suppress_routing_hint=suppress_routing_hint,
            yield_policy_override=yield_policy_override,
            sub_turn_kind=sub_turn_kind,
            delegate_depth=delegate_depth,
            stage_id_override=stage_id_override,
            state_capture=capture,
            continuation=continuation,
        )
    except ApprovalRequired as required:
        # Preserve the mid-turn handoff across the approval boundary. The
        # pending invocation carries the identity of the mode that owned
        # the effectful action (e.g. ``coding`` after a default -> coding
        # handoff). Without this, ``run_turn`` returns ``handoff_to=None``
        # and the host leaves ``current_mode_id`` at the turn's entry mode
        # (``default``). The subsequent ``/approve`` rebuilds the approval
        # identity from ``current_mode_id`` and the exact-match in
        # ``_identity_matches`` fails, stranding the approval. Surface the
        # owning mode as ``handoff_to`` so the host advances
        # ``current_mode_id`` before the user resumes — but only when it
        # differs from the entry mode, so an approval paused in the entry
        # mode does not fabricate a self-handoff.
        owning_mode = required.invocation.identity.mode_id or ""
        approval_result = _with_transcript(
            TurnResult(
                response_text=render_approval_request(required.invocation),
                pending_approval=required.invocation,
                tool_call_count=capture[0].total_tool_calls if capture else 0,
                called_tool_names=set(capture[0].called_tool_names) if capture else set(),
                effect_receipts=list(capture[0].effect_receipts) if capture else [],
                iteration_count=capture[0].iteration if capture else 0,
                prompt_tokens=capture[0].total_prompt_tokens if capture else 0,
                completion_tokens=capture[0].total_completion_tokens if capture else 0,
                total_tokens=capture[0].total_tokens if capture else 0,
                cached_tokens=capture[0].total_cached_tokens if capture else 0,
                reasoning_tokens=capture[0].total_reasoning_tokens if capture else 0,
                cache_creation_tokens=capture[0].total_cache_creation_tokens if capture else 0,
                duration_ms=capture[0].total_duration_ms if capture else 0,
                latency_ms=capture[0].total_latency_ms if capture else 0,
                per_model_usage=list(capture[0].per_model_usage.values()) if capture else [],
                per_mode_usage=list(capture[0].per_mode_usage.values()) if capture else [],
                pending_approval_tool_call_id=capture[0].pending_approval_tool_call_id
                if capture
                else "",
                pending_approval_recovery_item_id=capture[0].pending_approval_recovery_item_id
                if capture
                else "",
                handoff_to=owning_mode if owning_mode and owning_mode != mode_id else None,
            ),
            capture,
        )
        return await _with_history(approval_result, capture, hooks)
    return await _with_history(_with_transcript(result, capture), capture, hooks)


async def _with_history(result: TurnResult, capture: list[Any], hooks: TurnHooks) -> TurnResult:
    """Attach the turn's pack-history block; rehydration folds stale results from it."""
    if not capture:
        return result
    try:
        result.history = await finalize_turn_history(
            state=capture[0], hooks=hooks, tool_catalog=get_tool_catalog(), log=logger
        )
    except Exception as exc:  # pylint: disable=broad-except
        # Without the block rehydration keeps every result resident: costlier, never lossy.
        logger.warning("turn history finalize failed; rehydration will not fold: %s", exc)
    return result


def _with_transcript(result: TurnResult, capture: list[Any]) -> TurnResult:
    """Attach the captured turn transcript and model requests to ``result``."""
    if not capture:
        return result
    state = capture[0]
    if len(capture) > 1:
        result.continuation = capture[1]
    if state.messages is not None and not result.transcript:
        result.transcript = copy.deepcopy(state.messages[state.transcript_start :])
    if not result.model_requests:
        result.model_requests = list(state.model_requests)
    return result


async def execute_approved_invocation(
    *,
    invocation: ApprovalInvocation,
    hooks: TurnHooks,
) -> ToolResult | OperationResult:
    """Execute one host-approved invocation without replaying a model turn.

    The registry consumes the receipt while rebuilding the same digest from
    the saved invocation, live session policy, and owner-scoped pack config.
    """

    if invocation.session_plan_digest != hooks.identity.session_plan_digest:
        raise ValueError("Approval request belongs to a different session plan.")

    async def _dispatch(pool: MCPToolPool) -> ToolResult | OperationResult:
        # Tools that declare ``stream_output`` publish incremental lines on
        # the ``lisa.tool_output`` bus topic; the same turn-level subscription
        # pattern as _run_turn_inner applies here (approval resume also runs
        # inside the host process with the transport attached).
        _tool_output_bus = getattr(hooks.context_seams, "event_bus", None)

        async def _nested_tool_executor(tool_id: str, source_ctx: Any) -> ToolResult:
            tool_catalog = get_tool_catalog()
            definition = tool_catalog.get(tool_id)
            if definition is not None and definition.implementation_module is not None:
                tool_ctx = _to_tool_context(tool_id, source_ctx)
                tool_ctx.parameters = (
                    getattr(source_ctx, "parameters", None)
                    or getattr(source_ctx, "params", {})
                    or {}
                )
                tool_ctx.stream_output = bool(getattr(definition, "stream_output", False))
                tool_ctx.event_bus = _tool_output_bus
                tool_ctx.mcp_tool_call = mcp_tool_caller(pool)
                return await execute_tool(tool_id, tool_ctx)
            mcp_result = await pool.call_tool(
                tool_id,
                getattr(source_ctx, "parameters", {}) or {},
            )
            return ToolResult(
                tool_id=tool_id,
                output_text=mcp_result.output_text,
                error=mcp_result.output_text if mcp_result.is_error else "",
            )

        identity = invocation.identity
        common: dict[str, Any] = {
            "workspace_id": identity.workspace_id,
            "user_id": identity.user_id,
            "user_slug": identity.user_slug,
            "user_name": hooks.identity.user_name,
            "principal_key": hooks.identity.principal_key,
            "thread_store_slug": hooks.identity.thread_store_slug,
            "conversation_id": hooks.identity.conversation_id,
            "surface_type": cast(ConversationSurface, identity.surface_type),
            "surface_id": identity.surface_id,
            "memory_scope": cast(MemoryScope, identity.memory_scope),
            "mode_id": identity.mode_id,
            "query": "",
            "capability_binding_provider": hooks.services.capability_binding_provider,
            "approval_service": hooks.services.approval_service,
            "approval_request_id": invocation.request_id,
            "task_id": hooks.identity.task_id,
            "session_plan_digest": hooks.identity.session_plan_digest,
            "code_change_artifact_store": hooks.services.code_change_artifact_store,
            "data_dir": hooks.services.data_dir,
            "thread_dir": hooks.services.thread_dir,
            "turn_index": hooks.identity.turn_index,
            "turn_id": hooks.identity.turn_id,
            "parent_turn_id": hooks.identity.parent_turn_id,
            "parent_dispatch_id": hooks.identity.parent_dispatch_id,
            "model_router": hooks.context_seams.model_router,
            "request_recorder": hooks.models.record_request,
            "response_recorder": hooks.models.record_response,
            "sandbox_runner": getattr(hooks.services, "sandbox_runner", None),
        }
        if invocation.target_kind == "tool":
            _tool_def = get_tool_catalog().get(invocation.target_id)
            return await execute_tool(
                invocation.target_id,
                ToolExecutionContext(
                    tool_id=invocation.target_id,
                    parameters=invocation.parameters,
                    stream_output=bool(getattr(_tool_def, "stream_output", False))
                    if _tool_def
                    else False,
                    event_bus=_tool_output_bus,
                    mcp_tool_call=mcp_tool_caller(pool),
                    **common,
                ),
            )

        operation_context = OperationExecutionContext(
            operation_id=invocation.target_id,
            params=invocation.parameters,
            state_provider=hooks.services.state_provider,
            host=build_callable_host(
                complete_fn=hooks.models.complete or _noop_complete,
                resolve_model_fn=hooks.models.resolve_model or _default_resolve_model,
                read_authored_text_fn=getattr(
                    hooks.context_seams.content_registry,
                    "read_authored_text",
                    None,
                ),
                execute_tool_fn=_nested_tool_executor,
                execute_operation_fn=hooks.operations.execute_operation
                or _default_execute_operation,
                gateway_provider_fn=lambda: hooks.context_seams.provider_gateways,
            ),
            **common,
        )
        execute_operation_fn = hooks.operations.execute_operation or _default_execute_operation
        return await execute_operation_fn(invocation.target_id, operation_context)

    if hooks.tools.mcp_tool_pool is not None:
        return await _dispatch(hooks.tools.mcp_tool_pool)

    pool = MCPToolPool(hooks.tools.mcp_tool_servers)
    await pool.start()
    try:
        return await _dispatch(pool)
    finally:
        await pool.aclose()


def _turn_guard_surface(hooks: TurnHooks) -> SurfaceContext:
    """Build the turn's conversation surface for guard validation."""
    return SurfaceContext(
        surface_type=cast(ConversationSurface, hooks.identity.surface_type),
        surface_id=str(hooks.identity.surface_id or ""),
        memory_scope=cast(MemoryScope, hooks.identity.memory_scope),
        thread_owner_id=str(hooks.identity.user_id or ""),
    )


async def _validate_turn_input(hooks: TurnHooks, query: str) -> GuardResult:
    """Run the input guard against the turn's conversation surface.

    A sanitizing guard rewrites the query via ``sanitized_text``; the
    caller applies it for the remainder of the turn.
    """
    guard_surface = _turn_guard_surface(hooks)
    return await hooks.context_seams.input_guard.validate(query, guard_surface)


# ── Phase 1.5 helper ─────────────────────────────────────────────────────


# ── Durable position hydration helper ─────────────────────────────────────


def _hydrate_position_chain_satisfied(*, hooks: TurnHooks, chain_satisfied: set[str]) -> None:
    """Hydrate ``chain_satisfied`` from the wired position's ``completed_steps``.

    When a ``WorkflowPosition`` is wired, hydrate ``chain_satisfied`` from
    its ``completed_steps`` so a resumed turn does not re-suggest
    already-completed chain steps. The position is the durable form of this
    accumulator; ``chain_satisfied`` is its in-memory projection. Runs
    BEFORE the routing-hint computation so the hint sees the hydrated
    gap (the remaining consumer intents, not the already-done producers).
    This is the fix for the glm-5.2 self-assessment stall: after
    ``proceed``, the position's completed research/write steps are
    rehydrated and the router names the remaining consumer (coding) as the
    gap instead of re-offering the first producer (search).
    """
    if hooks.workflow.workflow_position is not None:
        try:
            _active_position = hooks.workflow.workflow_position()
        except Exception:  # pylint: disable=broad-except
            _active_position = None
        if _active_position is not None:
            for _step_id in getattr(_active_position, "completed_steps", ()):
                _step = (
                    _active_position.step_by_id(_step_id)
                    if hasattr(_active_position, "step_by_id")
                    else None
                )
                if _step is not None:
                    chain_satisfied.update(_step.satisfies_intents)


async def _pre_turn_slice_and_instructions(
    *,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    mode_config: Any,
    stage_id_override: str | None,
) -> tuple[list[SliceOutcome], str, str | None, str]:
    """Fire the pre-turn opportunistic slice and resolve mode/stage instructions.

    Fires before the model call so any state the recall/assemble hooks will
    read is fresh (the slice is bounded by the pressure curve), then resolves
    the one-mode-model instruction pair (Phase 6c): the mode body is the mode
    intro, and the current stage's body injects when the stage carries one.
    Synthesized stages have no body, so chat/action prompts are byte-identical
    to pre-stage-graph prompts. Workflow-mode body invariants are enforced at
    catalog load (validate_workflow_mode), so the reads here are lenient.
    """
    slice_outcomes: list[SliceOutcome] = []
    pre_turn_outcome = await _fire_slice(
        hooks=hooks,
        trigger=SliceMode.PRE_TURN,
        slice_outcomes=slice_outcomes,
    )
    if pre_turn_outcome is not None:
        hooks.lifecycle.last_slice_finished_at = time.monotonic()

    mode_instruction = get_mode_system_intro(mode_id)
    return slice_outcomes, mode_instruction, None, mode_instruction


# ── Pre-turn memory recall helper ───────────────────────────────────────────


async def _pre_turn_memory_recall(
    *,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    resolve_model: Callable[[str], Any],
    complete: Callable[..., Awaitable[Any]],
    exec_op: Callable[..., Awaitable[OperationResult]],
    mcp_tool_executor: Callable[[str, Any], Awaitable[ToolResult]],
    delegate_fn: Callable[..., Awaitable[DelegationResult]],
    fork_fn: Callable[..., Awaitable[ForkResult]],
    log: logging.Logger,
) -> str:
    """Opportunistically fire ``recall_memory`` before the model call.

    Surfaces relevant memories in the user message. Gated on
    memory_recall_enabled and a minimum query length so trivial queries
    ("ok", "thanks") don't waste a backend round-trip. A down memory
    backend is logged and swallowed — it never blocks the turn.
    """
    memory_snippet = ""
    if hooks.recall.enabled and query and len(query) >= hooks.recall.min_query_chars:
        try:
            recall_ctx = _build_minimal_context(
                mode_id=mode_id,
                query=query,
                resolve_model_fn=resolve_model,
                complete_fn=complete,
                read_authored_text_fn=getattr(
                    hooks.context_seams.content_registry,
                    "read_authored_text",
                    None,
                ),
                execute_tool_fn=mcp_tool_executor,
                execute_operation_fn=exec_op,
                gateway_provider_fn=lambda: hooks.context_seams.provider_gateways,
                state_provider=hooks.services.state_provider,
                capability_binding_provider=hooks.services.capability_binding_provider,
                approval_service=hooks.services.approval_service,
                code_change_artifact_store=hooks.services.code_change_artifact_store,
                sandbox_runner=getattr(hooks.services, "sandbox_runner", None),
                workspace_id=hooks.identity.workspace_id,
                user_id=hooks.identity.user_id,
                user_slug=hooks.identity.user_slug,
                user_name=hooks.identity.user_name,
                principal_key=hooks.identity.principal_key,
                thread_store_slug=hooks.identity.thread_store_slug,
                conversation_id=hooks.identity.conversation_id,
                surface_type=hooks.identity.surface_type,
                surface_id=hooks.identity.surface_id,
                memory_scope=hooks.identity.memory_scope,
                task_id=hooks.identity.task_id,
                session_plan_digest=hooks.identity.session_plan_digest,
                data_dir=hooks.services.data_dir,
                thread_dir=hooks.services.thread_dir,
                turn_index=hooks.identity.turn_index,
                delegate_fn=delegate_fn,
                fork_fn=fork_fn,
                model_router=hooks.context_seams.model_router,
                request_recorder=hooks.models.record_request,
                response_recorder=hooks.models.record_response,
            )
            recall_ctx.params = {
                "query": query,
                "limit": hooks.recall.limit,
                "deep": False,
            }
            recall_result = await exec_op("recall_memory", recall_ctx)
            if recall_result.output_text:
                memory_snippet = recall_result.output_text
                log.debug(
                    "pre-turn recall mode=%s chars=%d",
                    mode_id,
                    len(memory_snippet),
                )
        except Exception as exc:  # pylint: disable=broad-except
            log.warning("pre-turn memory recall failed: %s", exc)
    return memory_snippet


def _wire_delegate_fn(
    *,
    hooks: TurnHooks,
    delegate_depth: int,
    turn_budget: TurnBudget | None,
    execution_policy: ExecutionPolicy | None,
    turn_start_mono: float,
    logger_override: logging.Logger | None,
) -> Callable[..., Awaitable[DelegationResult]]:
    """Build the per-turn ``delegate_fn`` closure for the ``delegate`` operation.

    When the host provides its own ``hooks.operations.delegate_fn``, that
    takes precedence (custom delegation backend). Otherwise the kernel's
    ``_default_delegate_fn`` is used. The closure is built once per turn so
    every operation dispatched in this turn sees the same delegate hook.
    """
    _delegate_depth = delegate_depth
    if hooks.operations.delegate_fn is not None:
        return hooks.operations.delegate_fn

    async def _delegate_fn(
        spec: DelegationSpec,
        *,
        _hooks: TurnHooks = hooks,
        _budget: TurnBudget | None = turn_budget,
        _policy: ExecutionPolicy | None = execution_policy,
        _turn_start_mono: float = turn_start_mono,
        _depth: int = _delegate_depth,
        _logr: logging.Logger | None = logger_override,
    ) -> DelegationResult:
        return await _default_delegate_fn(
            spec,
            hooks=_hooks,
            turn_budget=_budget,
            execution_policy=_policy,
            depth=_depth + 1,
            turn_start_mono=_turn_start_mono,
            logger_override=_logr,
        )

    return _delegate_fn


def _wire_tool_output_events(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    on_stage_hook: Any,
    emit_tool_output_fn: Any,
    log: logging.Logger,
) -> tuple[Any, Callable[[dict[str, Any]], Awaitable[None]]]:
    """Wire the ``lisa.tool_output`` bus subscriber and the direct forwarder.

    Pack tools that declare ``stream_output: true`` publish incremental
    operator-visible lines on the ``lisa.tool_output`` event-bus topic
    (``ctx.event_bus``). When a bus is present, the returned subscriber
    re-emits each line through the same ``on_stage`` hook as a
    ``tool_output`` stage event so transports can render a live scrolling
    region. Without a bus (headless tests, MCP server) no subscription is
    made — the tool's publish call simply finds no subscribers. The second
    returned callable is the direct (non-bus) forwarder, for tests and fork
    children.
    """
    _tool_output_bus = getattr(hooks.context_seams, "event_bus", None)
    if _tool_output_bus is not None and hasattr(_tool_output_bus, "subscribe"):

        async def _on_tool_output_event(payload: dict[str, Any]) -> None:
            await emit_tool_output_fn(state, on_stage_hook, log, payload)

        _tool_output_bus.subscribe("lisa.tool_output", _on_tool_output_event)

    async def _emit_tool_output(data: dict[str, Any]) -> None:
        """Direct (non-bus) forwarder, for tests and fork children."""
        await emit_tool_output_fn(state, on_stage_hook, log, data)

    return _tool_output_bus, _emit_tool_output


def _wire_fork_fn(
    *,
    hooks: TurnHooks,
    pool: MCPToolPool,
    resolve_model: Callable[[str], Any],
    complete: Callable[..., Awaitable[Any]],
    exec_op: Callable[..., Awaitable[OperationResult]],
    turn_budget: TurnBudget | None,
    execution_policy: ExecutionPolicy | None,
    turn_start_mono: float,
    logger_override: logging.Logger | None,
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    max_tool_iterations: int,
) -> Callable[..., Awaitable[ForkResult]]:
    """Build the per-turn ``fork_fn`` closure for the pack-level ``fork`` operation.

    When the host provides its own ``hooks.operations.fork_fn``, that takes
    precedence. The closure captures the turn's hooks, pool, budget,
    execution policy, the wall-clock anchor, and the ``emit_stage``
    forwarder (built earlier so the fan-out emits fork stage events through
    it).
    """
    if hooks.operations.fork_fn is not None:
        return hooks.operations.fork_fn

    async def _fork_fn(
        spec: ForkSpec,
        *,
        _hooks: TurnHooks = hooks,
        _pool: MCPToolPool = pool,
        _resolve_model: Callable[[str], Any] = resolve_model,
        _complete: Callable[..., Awaitable[Any]] = complete,
        _exec_op: Callable[..., Awaitable[OperationResult]] = exec_op,
        _budget: TurnBudget | None = turn_budget,
        _policy: ExecutionPolicy | None = execution_policy,
        _turn_start: float = turn_start_mono,
        _logr: logging.Logger | None = logger_override,
        _emit: Callable[[str, dict[str, Any]], Awaitable[None]] | None = emit_stage,
        _max_iters: int = max_tool_iterations,
    ) -> ForkResult:
        return await _default_fork_fn(
            spec,
            hooks=_hooks,
            pool=_pool,
            resolve_model=_resolve_model,
            complete=_complete,
            exec_op=_exec_op,
            turn_budget=_budget,
            execution_policy=_policy,
            turn_start_mono=_turn_start,
            logger_override=_logr,
            emit_stage=_emit,
            max_tool_iterations_override=_max_iters,
        )

    return _fork_fn


def _wire_record_model_usage(
    *,
    state: _TurnState,
    mode_id: str,
    record_model_usage_fn: Any,
) -> Callable[..., None]:
    """Build the per-turn usage-recording closure.

    The closure merges one completion's counters into the per-model
    accumulator and accumulates into ``per_mode_usage`` keyed by the mode
    that actually ran the completion — read from ``state.active_mode_id``
    (kept current across mid-turn handoffs by ``_apply_mode_routing_context``),
    falling back to the loop-setup-captured entry mode for state objects
    that predate the field (the 2026-10-08 attribution fix: post-handoff
    completions billed to the entry mode).
    """

    def _record_model_usage(
        model_def: Any,
        *,
        p: int | None = None,
        c: int | None = None,
        t: int | None = None,
        ct: int | None = None,
        rt: int | None = None,
        d: float | None = None,
        lat: int | None = None,
        cc: int | None = None,
    ) -> None:
        """Merge one completion's counters into the per-model accumulator."""
        record_model_usage_fn(
            state,
            model_def,
            p=p,
            c=c,
            t=t,
            ct=ct,
            rt=rt,
            cc=cc,
            d=d,
            lat=lat,
            mode_id=str(getattr(state, "active_mode_id", "") or "") or mode_id,
        )

    return _record_model_usage


def _wire_budget_forces_final(
    *,
    state: _TurnState,
    turn_budget: TurnBudget | None,
    turn_start_mono: float,
    budget_forces_final_fn: Any,
) -> Callable[[], bool]:
    """Build the per-turn budget-exhaustion check closure."""

    def _budget_forces_final() -> bool:
        """Return True when the turn budget is exhausted."""
        return bool(budget_forces_final_fn(state, turn_budget, turn_start_mono))

    return _budget_forces_final


def _remaining_wall_seconds(
    *,
    turn_budget: TurnBudget | None,
    turn_start_mono: float,
) -> float | None:
    """Return the turn budget's remaining wall time in seconds; ``None`` = unbounded.

    ``max_wall_ms == 0`` (unlimited) and an unset budget both return
    ``None`` — callers treat ``None`` as "no wall bound". A spent budget
    returns ``0.0`` so a bound built from it fires immediately (there is
    no wall time left). Recomputed per call so a mid-turn deadline tracks
    wall-clock drift, not an armed snapshot.
    """
    if turn_budget is None or not turn_budget.max_wall_ms:
        return None
    if turn_start_mono <= 0:
        # No wall anchor was captured (non-turn callers); unbounded.
        return None
    elapsed_ms = int((time.monotonic() - turn_start_mono) * 1000)
    return max(0.0, (turn_budget.max_wall_ms - elapsed_ms) / 1000.0)


async def _bound_by_wall_deadline(awaitable: Awaitable[Any], deadline_s: float | None) -> Any:
    """Await one in-iteration step bounded by the turn's remaining wall time.

    ``budget_forces_final`` is only consulted at iteration boundaries, so a
    single slow iteration could previously overrun the wall budget: the
    2026-10-21 delegate incident had the child's armed 270s budget fire at
    boundaries while one in-flight model call (95s reasoning) plus the
    finalization tail crossed the registry's 300s hard cancel — the cancel
    discarded child work the child had ALREADY completed (applied edits,
    created worktree) because the turn never reached its own graceful
    finalization. Bounding each await by the remaining wall budget lets the
    deadline fire mid-iteration; the loop's ``except TimeoutError`` around
    the model call then breaks to finalization, which maps the partial work
    to an honest result before any outer hard cancel.

    ``None`` (no wall bound) awaits unbounded. ``<= 0.0`` (budget spent)
    skips the await entirely and raises ``TimeoutError`` without starting
    the underlying work — ``wait_for(fut, 0)`` raises ``CancelledError``
    from the awaiting frame on 3.12+, which must not escape into the
    turn's own task. The caller has already constructed the awaitable, so
    it is closed here before raising: a never-started coroutine that is
    merely dropped trips the GC's ``coroutine ... was never awaited``
    RuntimeWarning (2026-10-22: it fired at the end-of-turn
    checked-commit verifier, the boundary most often already spent).
    """
    if deadline_s is None:
        return await awaitable
    if deadline_s <= 0:
        close = getattr(awaitable, "close", None)
        if close is not None:
            close()
        raise TimeoutError("turn wall budget spent before the step started")
    return await asyncio.wait_for(awaitable, timeout=deadline_s)


def _wire_resolve_iteration_model(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    preferred_model_id: str | None,
    resolve_model: Callable[[str], Any],
    model_def: Any,
    query: str,
    mode_id: str,
    turn_budget: TurnBudget | None,
    log: logging.Logger,
    pregate_iteration1_model: Any,
    pregate_decision: Any,
    resolve_iteration_model_fn: Any,
) -> Callable[[int], Any]:
    """Build the per-turn iteration-model resolution closure.

    Reuses the pre-gate iteration-1 resolution so the router runs once per
    iteration, not twice. The pre-gate pass already evaluated the CEL rules
    for iteration 1 and captured any terminal action.
    """

    def _resolve_iteration_model(iteration_num: int) -> Any:
        if iteration_num == 1 and pregate_iteration1_model is not None:
            state.pending_router_decision = pregate_decision
            return pregate_iteration1_model
        pinned_def = getattr(state, "mode_model_def", None)
        if pinned_def is not None:
            # A mid-turn handoff re-resolved the per-mode pin for the mode
            # the turn is now in (``_execute_mid_turn_handoff``). Route
            # this iteration's resolution through the same tiered
            # resolver with the pinned def as the fallback, so the router
            # can still override per-iteration and
            # ``state.effective_model`` metadata stays accurate.
            return resolve_iteration_model_fn(
                state,
                iteration_num,
                hooks,
                str(getattr(pinned_def, "model_id", "") or preferred_model_id),
                resolve_model,
                model_def=pinned_def,
                query=query,
                mode_id=mode_id,
                turn_budget=turn_budget,
                log=log,
            )
        return resolve_iteration_model_fn(
            state,
            iteration_num,
            hooks,
            preferred_model_id,
            resolve_model,
            model_def=model_def,
            query=query,
            mode_id=mode_id,
            turn_budget=turn_budget,
            log=log,
        )

    return _resolve_iteration_model


async def _init_turn_routing_hint(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    mode_config: Any,
    capability_manifest: CapabilityManifest,
    preferred_model_id: str | None,
    suppress_routing_hint: bool,
    system_prompt: str,
    sys_segments: SystemPromptSegments,
    log: logging.Logger,
) -> tuple[str, str]:
    """Compute and inject the turn-start routing hint (Phase 1 tail).

    Unified FSM routing: capability-manifest-aware proactive hint injection.
    Compares the manifest against the user's query — if the current mode
    lacks tools the query seems to need, injects a routing hint into the
    system prompt as a dynamic segment. Also precomputes the forced-action
    decision (Phase 5: one enforcer) from the hint's target. Returns
    ``(routing_hint, system_prompt)``; the caller re-seeds ``sys_segments``
    and ``messages[0]`` from the returned prompt.
    """
    routing_hint = ""
    if not suppress_routing_hint:
        routing_hint = _compute_capability_routing_hint(
            mode_id=mode_id,
            query=query,
            capability_manifest=capability_manifest,
            routing_targets=get_routing_targets(mode_id) if mode_config else [],
            mode_config=mode_config,
            # Pass the hydrated chain memory so a resumed turn's hint names
            # the remaining gap (not already-completed steps). Without this
            # the turn-start hint re-suggests the first producer even when
            # the instance marks it complete (the glm-5.2 stall).
            extra_satisfied=state.chain_satisfied,
            planner_model_id=str(preferred_model_id or ""),
        )
    # The coordinator hint is also suppressed when ``suppress_routing_hint``
    # is set by the resume-in-flight gate: that gate already set
    # ``pending_planned_handoff`` to the next step's mode, so the
    # coordinator hint (which reads ``current_step_id`` — the step we are
    # parked on, not the next one) would compete with the synthesized
    # handoff and re-point at the current mode (the 2026-08-10 planning
    # loop: ``current_step_id=plan_1`` → coordinator hint says "go to
    # plan" → self-handoff → re-run ``plan_workflow`` → dead-end).
    coordinator_hint = (
        _coordinator_routing_hint(
            hooks=hooks,
            mode_id=mode_id,
            query=query,
        )
        if not suppress_routing_hint
        else ""
    )
    if coordinator_hint:
        routing_hint = coordinator_hint
    if routing_hint:
        log.info(
            "routing hint injected mode=%s hint_len=%d hint=%s",
            mode_id,
            len(routing_hint),
            routing_hint[:200],
        )
        # Dynamic routing segments are
        # registered alongside the stable base on ``sys_segments``; the flattened
        # prompt remains byte-identical to the pre-segmenting single string.
        # The hint goes ONLY into the dynamic segment — not also into the stable
        # base string — so the flattened output carries it exactly once.
        system_prompt = system_prompt + "\n\n" + routing_hint
        sys_segments.set_dynamic(N_ROUTING_HINT, routing_hint)
        # ── Forced-action enforcer: precompute the deterministic routing
        # decision (Phase 5: one enforcer). When the routing hint encodes
        # the routing — a ``fork:<csv>`` fan-out or any single-handoff
        # target (``plan``, ``search``, ``remember`` …) — the kernel has
        # already decided; the model is the executor. If it refuses to
        # call the expected tool — instead burning iterations on read-only
        # tools or returning empty completions (the 2026-07-27 fork
        # incident; the 2026-07-30 400k-token pre-plan burn; the
        # 2026-08-07 ``plan → remember → search`` stall) — the turn loop
        # forces the action itself after a small cap of non-compliant
        # dispatches rather than begging via nudges. Stored on ``state``
        # and consumed in the tool-dispatch branch; re-computed after each
        # handoff by the chained-hint block. The fork list wins when both
        # shapes are present (it is the more specific decision).
        _fork_targets = _compute_fork_targets(
            query=query,
            routing_targets=get_routing_targets(mode_id) if mode_config else [],
            mode_config=mode_config,
        )
        _hint_target_id = _extract_hint_target(routing_hint)
        _transition_target = (
            _hint_target_id if _hint_target_id and not _hint_target_id.startswith("fork") else ""
        )
        _forced_targets = _fork_targets or ([_transition_target] if _transition_target else [])
        from kernel.turn_phases._turn_state import ForcedAction

        state.forced_action = (
            ForcedAction(targets=list(_forced_targets)) if _forced_targets else None
        )
        log.info(
            "forced action computed: kind=%s targets=%s",
            state.forced_action.kind if state.forced_action else None,
            state.forced_action.targets if state.forced_action else [],
        )
    else:
        log.info(
            "no routing hint mode=%s (satisfies_intents=%s routing_targets=%s)",
            mode_id,
            getattr(mode_config, "satisfies_intents", None),
            get_routing_targets(mode_id) if mode_config else [],
        )
    await _publish_routing_decision(
        hooks=hooks,
        state=state,
        mode_id=mode_id,
        query=query,
        hint_text=routing_hint,
        # The suppress_routing_hint gate (delegate/fork children, resume
        # in-flight) withheld the computation entirely — record it as
        # suppressed so the ledger can distinguish "nothing to suggest"
        # from "computation withheld".
        suppressed=suppress_routing_hint,
        forced_kind=state.forced_action.kind if state.forced_action else "",
        forced_targets=list(state.forced_action.targets) if state.forced_action else [],
        forced_exempt=_model_forced_exempt(state),
        log=log,
    )
    return routing_hint, system_prompt


def _prepare_turn_messages_and_model(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    mode_config: Any,
    pre_briefing: str,
    memory_snippet: str,
    user_context: str,
    sys_segments: SystemPromptSegments,
    preferred_model_id: str | None,
    resolve_model: Callable[[str], Any],
    resolve_iteration_model_fn: Any,
    turn_budget: TurnBudget | None,
    log: logging.Logger,
) -> (
    tuple[
        list[dict[str, Any]],
        str,
        Any,
        Any,
        Any,
    ]
    | TurnResult
):
    """Phase-2 preamble: assemble messages and resolve the gated model.

    Seeds ``messages`` from the segment registry's flattened prompt, appends
    the user message (pre-turn briefing, memory recall, capability context,
    query), resolves the preferred model, runs the pre-gate iteration-1
    router escalation, and applies the capability gate. Returns either an
    early ``TurnResult`` (capability-gate block) or
    ``(messages, preferred_model_id, model_def, pregate_iteration1_model,
    pregate_decision)``.
    """
    # The segment registry was seeded from the stable base (harness + session
    # + customizations + mode + stage) before the routing-hint block; the hint
    # and any per-iteration lifecycle briefing live as keyed dynamic segments on
    # it. ``messages[0].content`` is always produced by ``sys_segments.flatten()``
    # so the rendered prompt stays byte-identical to the historical single
    # string while the stable prefix is never rewritten per-iteration.
    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_segments.flatten()}]
    pack_state = ""
    if hooks.context.prior_messages is not None and not state.sub_turn_kind:
        prior, pack_state = split_pack_state(hooks.context.prior_messages())
        messages.extend(_valid_rehydrate_messages(prior))

    # Build user message
    user_parts: list[str] = []
    if pack_state:
        # Rehydrated pack snapshots ride on the new user message, the first
        # message that differs from the previous turn's requests anyway.
        user_parts.append(f"## Pack State\n\n{pack_state}")
    if pre_briefing:
        user_parts.append(f"## Pre-turn Briefing\n\n{pre_briefing}")
    if memory_snippet:
        user_parts.append(f"## Memory Recall\n\n{memory_snippet}")
    if user_context:
        user_parts.append(user_context)
    user_parts.append(f"## User Query\n\n{query}")
    user_content = "\n\n".join(user_parts)
    messages.append({"role": "user", "content": user_content})
    state.messages = messages
    state.transcript_start = len(messages) - 1

    # Resolve preferred model. An explicit pin (the host's
    # ``model_alias_for_mode`` result, or a delegate ``model_alias``) wins.
    # Unpinned entries — delegate/fork children the kernel spawns itself —
    # resolve the entry mode's ``mode_models`` pin first, so a
    # coding_review → coding_execute delegate runs coding_execute's model
    # instead of the ``default`` pin.
    if isinstance(preferred_model_id, str) and preferred_model_id.strip():
        preferred_model_id = preferred_model_id.strip()
        model_def = resolve_model(preferred_model_id)
    else:
        _mode_pin = _resolve_mode_model_pin(
            target_stage=mode_id,
            target_mode_config=mode_config,
            resolve_model=resolve_model,
            log=log,
        )
        if _mode_pin is not None:
            preferred_model_id, model_def = _mode_pin
        else:
            # Nothing resolved: let the seam raise its own diagnostic.
            preferred_model_id = (
                mode_config.default_model
                if mode_config and mode_config.default_model
                else "default"
            )
            model_def = resolve_model(preferred_model_id)

    # The routing context is established through the single writer
    # (``_apply_mode_routing_context``): the active mode id and the
    # mode's required capabilities land on ``state`` so the router's
    # iteration-1 selection (below) reads them off ``state``. The model
    # pin stays as the caller resolved it — at entry the pin IS the
    # entry mode's (``at_handoff=False`` skips the re-resolution).
    _apply_mode_routing_context(
        state=state,
        mode_id=mode_id,
        mode_config=mode_config,
        resolve_model=resolve_model,
        log=log,
        at_handoff=False,
    )

    # ── Pre-gate router escalation (iteration 1) ───────────────────────
    # Run the model router once for iteration 1 *before* the capability
    # gate. The gate is documented as the safety net behind the router:
    # the router's ``"code" in route.required_capabilities → <model>``
    # rule should escalate to a capable model first, and the gate catches
    # the cases where the router declined or returned None. Running the
    # gate on the static preferred model before the router (the previous
    # ordering) hard-blocked turns the router would have rescued — e.g.
    # a default model lacking ``code`` entering coding mode with a router
    # rule that re-routes to a code-capable model. The gate now validates
    # the router-resolved model; if the router is absent or declines,
    # ``resolve_iteration_model`` falls back to ``model_def`` and the
    # gate retains its original advisory/hard-block semantics.
    state.iteration = 1
    _resolved_for_gate = resolve_iteration_model_fn(
        state,
        1,
        hooks,
        preferred_model_id,
        resolve_model,
        model_def=model_def,
        query=query,
        mode_id=mode_id,
        turn_budget=turn_budget,
        log=log,
    )
    if _resolved_for_gate is not None:
        model_def = _resolved_for_gate
    # Cache the pre-gate iteration-1 resolution so the tool loop reuses it
    # instead of re-invoking the router (which would double-run the CEL
    # rules and could re-emit a terminal action). ``_pregate_decision``
    # carries any ``finish``/``transition_to`` decision the router made.
    _pregate_iteration1_model = model_def
    _pregate_decision = state.pending_router_decision
    state.iteration = 0
    state.effective_model = model_def

    # ── Capability gate ────────────────────────────────────────────────
    # When the mode declares ``required_capabilities`` (pack-authored
    # ``ModelCapability`` strings) and a model router is wired, validate the
    # resolved model's declared capabilities before the tool loop starts. If
    # the model is missing a required capability, return a clear user-facing
    # block instead of letting a weak model reach for write-effect tools it
    # cannot use reliably (e.g. gemma4:cloud calling ``coding_create_worktree``
    # for a "write a roadmap" request it can't actually complete). When no
    # router is wired, the gate is advisory (no block) — a host without a
    # router has no escalation path, so blocking would dead-end. The gate is
    # the safety net behind the router: the router's ``required_capabilities
    # includes "code"`` rule should have already escalated to a capable model;
    # the gate catches the cases where the router declined or returned None.
    _cap_block = _validate_model_capabilities(
        mode_config=mode_config,
        model_def=model_def,
        preferred_model_id=preferred_model_id,
        router_wired=hooks.context_seams.model_router is not None,
    )
    if _cap_block is not None:
        log.warning(
            "capability gate blocked turn mode=%s model=%s missing=%s",
            mode_id,
            getattr(model_def, "model_id", preferred_model_id),
            _cap_block.missing,
        )
        return _cap_block.result
    log.debug(
        "capability gate passed: mode=%s model=%s",
        mode_id,
        getattr(model_def, "model_id", preferred_model_id),
    )
    return messages, preferred_model_id, model_def, _pregate_iteration1_model, _pregate_decision


def _append_completion_block(content: str, block_message: str) -> str:
    """Append a completion-contract block message below surfaced content.

    Blocks mark the turn ``blocked`` and set ``block_origin``; the message
    rides as a footnote so surfaced content (the model's prose or a
    lifecycle diagnostic such as the stuck-in-stage cap-pause) is never
    swallowed. Regression for the 2026-10-03 turns 477/478 incident: a
    checked-commit block replaced the cap-pause diagnostic with its
    one-line reason, hiding why the turn paused.

    Idempotent (2026-10-18 incident): when the block message is already
    the trailing footnote, the content is returned unchanged. A model can
    echo a previously-appended block it re-read from the thread record
    (older entries that predate the soft-accept fix carry the trailer in
    their persisted ``response_text``, and the recent-conversation digest
    feeds those texts back); appending again produced the doubled block
    the 21:13 turn surfaced.
    """
    if not content.strip():
        return block_message
    stripped = content.rstrip()
    if stripped.endswith(block_message):
        return stripped
    return stripped + "\n\n" + block_message


def _apply_turn_completion_contract(
    *,
    state: _TurnState,
    mode_id: str,
    mode_config: Any,
    content: str,
    yielded: bool,
    checked_commit_evidence: TaskCompletionEvidence | None,
    log: logging.Logger,
    accepted_without_worktree: bool = False,
) -> tuple[str, bool, str, str]:
    """Apply the parent-turn completion contract (Phase 8) to the final content.

    Resolves the completion contract against the turn's receipts and mutates
    ``content`` / block state accordingly: a pre-existing failure marks the
    turn blocked; surfaced prose, chat-read, and footnote decisions append the
    authored no-write warning; the ``no_tools`` and ``task_completion`` blocks
    append their failure message below any surfaced content (never replace
    it — the 2026-10-03 incident: a checked-commit block swallowed the
    cap-pause diagnostic, hiding why the turn stopped) and stand alone only
    when the turn surfaced no content. Returns
    ``(content, turn_blocked, block_origin, completion_contract)``.

    ``completion_contract`` is the audit stamp for a non-default contract
    outcome: ``"diagnostic_soft_accept"`` when a checked-commit turn was
    accepted without a verified commit on a declared diagnostic task.
    """
    contract_decision = resolve_completion_contract(
        mode_id=mode_id,
        mode_kind=mode_config.mode_kind if mode_config else "chat",
        content=content,
        action_tool_ids=state.action_tool_ids,
        effect_receipts=state.effect_receipts,
        called_tool_names=state.called_tool_names,
        total_tool_calls=state.total_tool_calls,
        sub_turn_kind=state.sub_turn_kind,
        yielded=yielded,
        routing_misfire_prose=state.routing_misfire_prose,
        dense_content_min_chars=_kernel_settings.chat_mode_dense_content_min_chars,
        preexisting_block=bool(
            state.entry_failed
            or state.plan_failed
            or (state.fork_results and any(r.status != "ok" for r in (state.fork_results or [])))
        ),
        # Soft-accepted diagnostic turns skip the checked-commit contract
        # entirely: passing ``checked_commit`` with a None evidence would
        # re-arm the same mislabeling block the soft-accept just declined
        # (the resolver falls back to "No current checked commit for this
        # task." when the evidence is None).
        task_completion=(
            "none"
            if accepted_without_worktree
            else (mode_config.task_completion if mode_config else "none")
        ),
        checked_commit_verified=(
            checked_commit_evidence.verified if checked_commit_evidence is not None else False
        ),
        checked_commit_reason=(
            checked_commit_evidence.reason
            if checked_commit_evidence is not None
            else "No current checked commit for this task."
        ),
    )

    turn_blocked = False
    block_origin = ""

    if isinstance(contract_decision, PreexistingFailureBlock):
        turn_blocked = True
    elif isinstance(contract_decision, BlockNoCheckedCommit):
        content = _append_completion_block(content, contract_decision.block_message)
        turn_blocked = True
        block_origin = "task_completion"
    elif isinstance(contract_decision, SurfaceProseWithFootnote):
        log.warning(
            "parent turn mode=%s aborted a synthesized action-tool "
            "dispatch (missing required params) on a zero-dispatch "
            "turn; surfacing the model's prose with the no-write "
            "warning instead of blocking as no_tools",
            mode_id,
        )
        _action_names = ", ".join(f"`{t}`" for t in sorted(contract_decision.action_tool_ids))
        _warning = render_no_write_warning(action_names=_action_names)
        if _warning:
            content = content.rstrip() + "\n\n" + _warning
    elif isinstance(contract_decision, ChatSoftAccept):
        log.info(
            "parent turn mode=%s completed with no verified write, but "
            "is a chat mode that did read-only work and produced dense "
            "content (%d chars); accepting as successful.",
            mode_id,
            contract_decision.content_len,
        )
    elif isinstance(contract_decision, ChatReadFootnote):
        log.warning(
            "parent turn mode=%s completed with no verified write for its "
            "mode's action tools %s; appending warning footnote",
            mode_id,
            sorted(contract_decision.action_tool_ids),
        )
        _action_names = ", ".join(f"`{t}`" for t in sorted(contract_decision.action_tool_ids))
        _warning = render_no_write_warning(action_names=_action_names)
        if _warning:
            content = content.rstrip() + "\n\n" + _warning
    elif isinstance(contract_decision, BlockNoVerifiedWrite):
        log.warning(
            "parent turn mode=%s completed with no verified write for its "
            "mode's action tools %s; blocking as no_tools (hallucinated success)",
            mode_id,
            sorted(contract_decision.action_tool_ids),
        )
        content = _append_completion_block(content, contract_decision.block_message)
        turn_blocked = True
        block_origin = "no_tools"
    elif isinstance(contract_decision, AcceptTurn):
        pass
    # Stamp only a turn that actually accepted: a pre-existing entry/plan/fork
    # failure blocks the turn regardless of the soft-accept, and stamping it
    # would claim a diagnostic completion that never happened.
    completion_contract = (
        "diagnostic_soft_accept" if accepted_without_worktree and not turn_blocked else ""
    )
    return content, turn_blocked, block_origin, completion_contract


def _append_post_turn_content(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    content: str,
    pre_handoff_text: str,
    log: logging.Logger,
) -> str:
    """Apply the post-turn content decorations: progress, pre-handoff, plan prefix.

    In order: appends the workflow progress summary when an active position
    has remaining steps (origin-blind); prepends any pre-handoff text
    captured before a forced transition; prepends the staged plan prefix
    from the Phase-1 planner path. Returns the decorated content.
    """
    # ── Workflow progress rendering ───────────────────────────────
    # When a position is active and has remaining steps, append a short
    # progress summary so the user sees which step just finished and
    # what's next. Origin-blind: applies to ad-hoc, session_plan, and
    # plan_workflow_op positions alike — ``render_workflow_progress`` is
    # already origin-blind. Only appended when there is visible content
    # (don't append to an empty error response).
    if content and hooks.workflow.workflow_position is not None:
        try:
            _progress_position = hooks.workflow.workflow_position()
        except Exception:  # pylint: disable=broad-except
            _progress_position = None
        if _progress_position is not None and _progress_position.declared_steps:
            try:
                from kernel.workflow_position import (
                    is_complete as _position_is_complete,
                )
                from kernel.workflow_position import (
                    render_workflow_progress,
                )

                if not _position_is_complete(_progress_position):
                    _progress = render_workflow_progress(_progress_position)
                    if _progress:
                        content = f"{content}\n\n{_progress}"
            except Exception as exc:  # pylint: disable=broad-except
                log.warning("render_workflow_progress failed: %s", exc)

    # ── Pre-handoff text prepend ──────────────────────────────────────
    # If a forced transition was synthesized mid-turn and the model had
    # produced visible text before the handoff, that text was captured in
    # ``pre_handoff_text``. Prepend it to the final content so the user
    # sees the complete answer (the pre-handoff text + the post-handoff
    # mode's response). Without this the pre-handoff text is silently
    # discarded when the next iteration overwrites ``content``.
    if pre_handoff_text and content:
        content = f"{pre_handoff_text}\n\n{content}"
    elif pre_handoff_text:
        content = pre_handoff_text

    # ── Plan prefix (in-loop planner handoff) ─────────────────────────
    # The Phase-1 planner path stages the rendered plan block on
    # ``state.plan_prefix`` instead of prepending it to a recursive child
    # turn's response (the recursion is deleted — the first step runs
    # in-loop via ``pending_planned_handoff``). Prepend it here so the user
    # sees the plan at the top, followed by the first step's output. Only
    # when there is content to prefix (a plan-failure recovery prompt or an
    # empty turn leaves the prefix unstaged).
    if state.plan_prefix and content:
        content = f"{state.plan_prefix}\n\n{content}"
    return content


def _poll_operator_signal(hooks: TurnHooks) -> str:
    """Poll the host's operator signal once (Phase: pause/stop/terminate).

    Polls at the top of the loop, before the resolver. ``None`` (host did
    not wire it) is zero overhead. The signal is terminal: the resolver
    produces the matching action this iteration, the loop breaks before
    the model call. In-flight tool dispatches from the prior iteration
    already completed.
    """
    if hooks.lifecycle.operator_signal is not None:
        try:
            return hooks.lifecycle.operator_signal() or ""
        except Exception:  # pylint: disable=broad-except
            return ""
    return ""


async def _resolve_iteration_lifecycle(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    mode_config: Any,
    yield_policy_override: YieldPolicy | None,
    max_tool_iterations: int,
    per_step_max_iterations: int,
    per_step_max_tool_calls: int,
    max_handoffs_per_turn: int,
    budget_forces_final: Callable[[], bool],
    pending_yield: YieldAction | None,
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    log: logging.Logger,
) -> tuple[int, Any]:
    """Run the per-iteration lifecycle resolver and emit turn-decision telemetry.

    Fetches open recovery records, builds the unified ``turns_in_stage``
    stall counter and the resolver's ``_TurnStateView``, polls the operator
    signal, calls ``resolve_lifecycle_action``, and publishes the
    ``turn.decision`` telemetry event. Returns
    ``(turns_in_stage, lifecycle_action)``.
    """
    # ── Unified turn lifecycle: resolver-driven decisions ──────────
    # The pure ``resolve_lifecycle_action()`` resolver owns every
    # iteration-level decision: recovery stall, handoff-loop backstop,
    # forced-fork/plan enforcers, iteration cap, resource-budget
    # exhaustion, per-step budget, stuck-in-stage cap/threshold. The
    # loop builds the resolver inputs from ``state`` / ``hooks``,
    # calls the resolver, and applies the returned action. This
    # replaces the ~10 scattered in-loop guards (Phases 1-4 of the
    # cutover) with one decision point.

    # Fetch recovery records once per iteration (the resolver needs them).
    _open_records: list[Any] = []
    if hooks.services.recovery_service is not None:
        try:
            _open_records = await hooks.services.recovery_service.list_open(
                _build_recovery_identity(hooks)
            )
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "recovery store unreadable; resolver sees no open records (fail closed): %s",
                exc,
            )
            _open_records = []

    # Historical workflow turns are not iterations in this turn's budget.
    # Every user turn gets a fresh stall budget; transitions reset it too.
    _turns_in_stage = state.step_iteration
    if hooks.workflow.workflow_position is not None:
        _wf_position = hooks.workflow.workflow_position()
        if _wf_position is not None:
            await emit_stage(
                "workflow_stage",
                {
                    "mode_id": mode_id,
                    "stage_id": _wf_position.stage_id,
                    "turn_count": _wf_position.turn_count,
                    "_state.iteration": state.iteration,
                },
            )

    _resolver_settings = _LRS(
        max_tool_iterations=max_tool_iterations,
        per_step_max_iterations=per_step_max_iterations,
        per_step_max_tool_calls=per_step_max_tool_calls,
        stage_checkpoint_iteration_ratio=_kernel_settings.stage_checkpoint_iteration_ratio,
        stage_checkpoint_tool_call_ratio=_kernel_settings.stage_checkpoint_tool_call_ratio,
        stage_nudge_threshold=_kernel_settings.stage_nudge_threshold,
        stage_nudge_cap=_kernel_settings.stage_nudge_cap,
        forced_action_non_compliant_cap=_kernel_settings.forced_action_non_compliant_cap,
        max_handoffs_per_turn=max_handoffs_per_turn,
        write_rescue_mode=_kernel_settings.write_rescue_mode,
    )
    _forced = state.forced_action
    _operator_signal = _poll_operator_signal(hooks)
    _resolver_state = _TSV(
        iteration=state.iteration,
        step_iteration=state.step_iteration,
        step_tool_calls=state.step_tool_calls,
        total_tool_calls=state.total_tool_calls,
        token_cap_hit=getattr(state, "token_cap_hit", False),
        turns_in_stage=_turns_in_stage,
        budget_exhausted=budget_forces_final() if pending_yield is None else False,
        forced_action_target=(
            f"fork:{_forced.target_csv}"
            if _forced is not None and _forced.kind == "fork"
            else (_forced.target_csv if _forced is not None else "")
        ),
        forced_action_non_compliant_dispatches=(
            _forced.non_compliant_dispatches if _forced is not None else 0
        ),
        # Same trust predicate as the dispatch-loop enforcer
        # (``_enforce_forced_action_on_dispatch``): frontier / reasoning /
        # structured_reliability >= ``_PLAN_MODEL_RELIABILITY_EXEMPT``.
        # The resolver reads this flag instead of the model so the two
        # enforcer sites cannot drift apart.
        forced_action_exempt=(
            getattr(state.effective_model, "cost_tier", "") == "frontier"
            or bool(getattr(state.effective_model, "reasoning_model", False))
            or float(getattr(state.effective_model, "structured_reliability", 0.0) or 0.0)
            >= _PLAN_MODEL_RELIABILITY_EXEMPT
        ),
        handoff_count=state.handoff_count,
        operator_signal=_operator_signal,
        stage_checkpoint_step=state.stage_checkpoint_step,
        stage_checkpoint_kind=state.stage_checkpoint_kind,
        action_tool_ids=frozenset(state.action_tool_ids),
        has_write_receipt=any(
            r.capability_id in state.action_tool_ids
            or bare_tool_name(r.capability_id) in state.action_tool_ids
            for r in state.effect_receipts
            if r.effect in ("write", "external_write")
        ),
        has_read_receipt=any(r.effect in ("read", "execute") for r in state.effect_receipts),
        consecutive_tool_errors=state.consecutive_tool_errors,
        last_error_tool=state.last_error_tool,
    )
    _active_position_for_resolver: Any = None
    if hooks.workflow.workflow_position is not None:
        try:
            _active_position_for_resolver = hooks.workflow.workflow_position()
        except Exception:  # pylint: disable=broad-except
            _active_position_for_resolver = None

    _lifecycle_action = _resolve_lifecycle(
        state=_resolver_state,
        mode_id=mode_id,
        mode_yield_policy=_resolve_yield_policy(mode_config, yield_policy_override),
        settings=_resolver_settings,
        router_decision=state.pending_router_decision,
        workflow_position=_active_position_for_resolver,
        recovery_records=_open_records,
    )

    # Record checkpoint issuance structurally so the directive fires at
    # most once per workflow step: the resolver reads the step id from the
    # view, and the loop persists the issuance onto the mutable state here.
    # Model prose acknowledging the checkpoint does not clear it.
    _checkpoint_step = getattr(_lifecycle_action, "stage_checkpoint_step", "")
    if _checkpoint_step:
        state.stage_checkpoint_step = _checkpoint_step
        state.stage_checkpoint_kind = getattr(_lifecycle_action, "stage_checkpoint_kind", "")

    # ── Turn decision telemetry ──────────────────────────────────
    if hooks.context_seams.event_bus is not None:
        try:
            _action_type = type(_lifecycle_action).__name__
            _action_reason = getattr(_lifecycle_action, "reason", "") or getattr(
                _lifecycle_action, "rationale", ""
            )
            await hooks.context_seams.event_bus.publish(
                "turn.decision",
                {
                    "mode_id": mode_id,
                    "turn_index": hooks.identity.turn_index,
                    "turn_id": hooks.identity.turn_id or None,
                    "parent_turn_id": hooks.identity.parent_turn_id or None,
                    "parent_dispatch_id": hooks.identity.parent_dispatch_id or None,
                    "user_slug": hooks.identity.user_slug,
                    # Which thread the row belongs to. Turn indices are
                    # per-thread, so two conversations of one user collide on
                    # the same index; without this the ledger rows of one
                    # thread join onto another's turns.
                    "thread_store_slug": hooks.identity.thread_store_slug,
                    "iteration": state.iteration,
                    "turns_in_stage": _turns_in_stage,
                    "action_type": _action_type,
                    "action_reason": _action_reason,
                    "total_tool_calls": state.total_tool_calls,
                    "write_receipts": sum(
                        1 for r in state.effect_receipts if r.effect in ("write", "external_write")
                    ),
                    "read_receipts": sum(
                        1 for r in state.effect_receipts if r.effect in ("read", "execute")
                    ),
                    # The model call whose output this decision resolved
                    # (Evidence Envelope §2). ``None`` means the decision was not
                    # attributable to a single call (a workflow-position yield,
                    # or a legacy path with no call in flight).
                    "call_id": state.current_call_id or None,
                    # Soft pre-exhaustion checkpoint issuance (C2): the
                    # resolver records the directive on the mutable state
                    # above, so persist the same kind/step pair here. A
                    # checkpoint is measurable only if the decision row that
                    # carried it can be found in the forensic ledger.
                    "stage_checkpoint_kind": state.stage_checkpoint_kind or None,
                    "stage_checkpoint_step": state.stage_checkpoint_step or None,
                },
            )
        except Exception as _bus_exc:  # pylint: disable=broad-except
            log.debug("turn.decision telemetry publish failed: %s", _bus_exc)
    return _turns_in_stage, _lifecycle_action


def _per_iteration_nudges(
    *,
    state: _TurnState,
    mode_id: str,
    max_tool_iterations: int,
    turns_in_stage: int,
    pending_yield: YieldAction | None,
    log: logging.Logger,
    max_turn_tool_calls: int = 0,
) -> tuple[str, str]:
    """Build this iteration's one-shot midpoint write-nudge and read-loop nudge.

    The midpoint write-nudge fires when a mode with action tools has done
    only read-only calls (sub-turn children at the iteration midpoint;
    parent turns ``write_deadline_margin`` iterations before the stage
    cap). The read-loop nudge is the reciprocal: it fires once at the
    stage threshold for turns with read/execute receipts and zero write
    attempts. Both share the one-shot briefing channel (Phase 7: one
    control channel) and set one-shot latches on ``state``. Returns
    ``(midpoint_nudge_text, read_loop_nudge_text)`` — empty strings when
    the respective nudge does not fire.
    """
    # ── Midpoint write-nudge (sub-turn child OR parent turn) ───────
    # A turn whose mode declares action tools gets a ONE-SHOT nudge
    # when it has done only read-only calls so far, telling it to
    # commit to a write or yield. Two trigger shapes share one latch
    # (``write_nudge_fired`` on ``_TurnState``):
    #
    # - **Sub-turn child** (fork/delegate): fires at the iteration
    #   midpoint (``iteration > max_tool_iterations // 2``). Converts
    #   the silent read-loop → no_tools abort (2026-08-03 incident)
    #   into either a real write or an honest yield.
    # - **Parent turn**: fires ``write_deadline_margin`` iterations
    #   *before* the stuck-in-stage cap would pause the turn, using
    #   the unified ``turns_in_stage`` counter. This gives a
    #   capture mode (``researcher``/``reviewer``/``executor``) a
    #   final chance to call ``markdown_forge_document`` /
    #   ``okf_emit_concept`` rather than ending blocked as
    #   ``no_tools`` (hallucinated success) when the cap fires. The
    #   pre-cap margin is the dial — ``0`` disables the parent
    #   nudge; ``1`` fires one iteration before the cap.
    #
    # The nudge fires exactly once per turn (``write_nudge_fired``);
    # the sub-turn contract block in the briefing carries the same
    # signal every iteration, this is the escalated mid-run version.
    # Transport (Phase 7: one control channel): this iteration's
    # appended lifecycle briefing.
    _midpoint_nudge_text = ""
    _parent_write_deadline = (
        not state.sub_turn_kind
        and _kernel_settings.write_deadline_margin > 0
        and turns_in_stage
        >= _kernel_settings.stage_nudge_cap - _kernel_settings.write_deadline_margin
    )
    if (
        state.action_tool_ids
        and not state.write_nudge_fired
        and not (state.called_tool_names & state.action_tool_ids)
        and not any(
            r.capability_id in state.action_tool_ids
            for r in state.effect_receipts
            if r.effect in ("write", "external_write")
        )
        # A turn with read/execute receipts did real read-only work;
        # a read-only turn in a write-capable mode does not need a
        # "commit or yield" nudge (the 2026-08-27 read-receipt fix —
        # the cloudservers read query was nudged toward the destructive
        # write tools it had no reason to call).
        and not any(r.effect in ("read", "execute") for r in state.effect_receipts)
        and (
            _parent_write_deadline
            or (state.sub_turn_kind and state.iteration > max_tool_iterations // 2)
        )
        and pending_yield is None
    ):
        state.write_nudge_fired = True
        _action_list = ", ".join(sorted(state.action_tool_ids))
        log.info(
            "write-nudge (kind=%s mode=%s iteration=%d turns_in_stage=%d "
            "remaining=%d zero_writes); nudging to commit or yield",
            state.sub_turn_kind or "parent",
            mode_id,
            state.iteration,
            turns_in_stage,
            max_tool_iterations - state.iteration,
        )
        # The nudge prose is authored Markdown loaded through
        # ``kernel.context.sub_turn_contract`` (``prompts/
        # sub_turn/midpoint_write_nudge.md``); only the action-list
        # substitution glue lives here. The same prose applies to
        # parent turns and sub-turn children — both are "past the
        # deadline with zero writes."
        _midpoint_nudge_text = render_sub_turn_midpoint_nudge(
            action_list=_action_list,
        )

    # ── Read-loop nudge (reciprocal of the write-nudge) ─────────────
    # The 2026-08-27 read-receipt fix correctly exempted read-only
    # turns from the write-nudge (read-only work is honest), but that
    # left NO guard for a pure-read loop that never converges: the
    # 2026-09-04 executor fetch_page burn (30 calls, cap-pause) and
    # the 2026-09-17 researcher web_search burn (15 iterations, zero
    # synthesis) both ran to the stage cap with only read receipts.
    # This nudge fires once at the stage threshold for turns with
    # read/execute receipts and zero write attempts, telling the
    # model to synthesize what it has and land it (or hand off).
    # Transport: same one-shot briefing channel as the write-nudge.
    _read_loop_nudge_text = ""
    _read_receipts = any(r.effect in ("read", "execute") for r in state.effect_receipts)
    _write_attempts = any(
        bare_tool_name(n) in state.action_tool_ids or n in state.action_tool_ids
        for n in state.called_tool_names
    )
    _near_call_budget = (
        max_turn_tool_calls > 0
        and _kernel_settings.budget_nudge_remaining_calls > 0
        and max_turn_tool_calls - state.total_tool_calls
        <= _kernel_settings.budget_nudge_remaining_calls
    )
    if (
        (turns_in_stage >= _kernel_settings.stage_nudge_threshold or _near_call_budget)
        and not state.read_loop_nudge_fired
        and not state.write_nudge_fired
        and _read_receipts
        and not _write_attempts
        and not any(
            r.capability_id in state.action_tool_ids
            for r in state.effect_receipts
            if r.effect in ("write", "external_write")
        )
        and pending_yield is None
    ):
        state.read_loop_nudge_fired = True
        _retrieval_calls = getattr(state, "retrieval_calls", 0)
        _retrieval_distinct = len(getattr(state, "retrieval_distinct_args", ()) or ())
        _retrieval_repeats = max(0, _retrieval_calls - _retrieval_distinct)
        log.info(
            "read-loop nudge (mode=%s iteration=%d turns_in_stage=%d "
            "read_receipts=True zero_writes retrieval_calls=%d "
            "retrieval_repeats=%d); nudging to synthesize and land",
            mode_id,
            state.iteration,
            turns_in_stage,
            _retrieval_calls,
            _retrieval_repeats,
        )
        # The nudge prose is authored Markdown loaded through
        # ``kernel.context.sub_turn_contract`` (``prompts/
        # sub_turn/read_loop_nudge.md``); only the retrieval-count
        # substitution glue lives here.
        _read_loop_nudge_text = render_read_loop_nudge(
            retrieval_calls=_retrieval_calls,
            retrieval_repeats=_retrieval_repeats,
        )
    return _midpoint_nudge_text, _read_loop_nudge_text


def _stamp_stream_timings(
    timings: dict[str, Any] | None,
    *,
    chunk_count: int,
    elapsed_ms: float,
    timed_out: bool = False,
) -> None:
    """Finalize one stream's MODEL-CALL-ARCHIVE §2 timing facts."""
    if timings is None:
        return
    timings["chunk_count"] = chunk_count
    timings["elapsed_ms"] = elapsed_ms
    if timed_out:
        timings["timed_out"] = True
    timings.setdefault("time_to_first_token_ms", None)


def _stamp_first_token(
    timings: dict[str, Any] | None, chunk: StreamedChunk, started: float
) -> None:
    """Record time-to-first-token for the first content-bearing chunk."""
    if (
        timings is not None
        and "time_to_first_token_ms" not in timings
        and (chunk.content or chunk.reasoning_content or chunk.tool_call_deltas)
    ):
        timings["time_to_first_token_ms"] = (time.perf_counter() - started) * 1000.0


async def _complete_and_archive(
    gateway: Any,
    request: CompletionRequest,
    *,
    archive_response: Callable[..., None] | None,
    started: float,
) -> Any:
    """Complete once, archiving the response pair at the call's boundary.

    A failing call records ``error`` (or ``cancelled``) and re-raises
    verbatim — the record must not swallow the real outcome (Spec §2).
    """
    try:
        result = await gateway.complete(request)
    except BaseException as exc:  # pylint: disable=broad-except
        if archive_response is not None:
            archive_response(
                result=None,
                outcome="cancelled" if isinstance(exc, asyncio.CancelledError) else "error",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                error=exc,
            )
        raise
    if archive_response is not None:
        archive_response(
            result=result, outcome="ok", elapsed_ms=(time.perf_counter() - started) * 1000.0
        )
    return result


async def _collect_stream(
    stream_gateway_fn: Any,
    completion_request: CompletionRequest,
    on_delta: Callable[[str, str], Awaitable[None]] | None,
    timings: dict[str, Any] | None = None,
) -> tuple[list[StreamedChunk], float]:
    """Consume one ``complete_stream`` generator, forwarding deltas to ``on_delta``.

    Returns ``(chunks, elapsed_ms)``. Bare metadata chunks (no
    ``content``/``reasoning_content``) are collected but not forwarded —
    transports only need to see real text.

    ``timings`` is an optional out-param the response recorder reads for the
    MODEL-CALL-ARCHIVE §2 streaming facts: ``time_to_first_token_ms`` (first
    chunk carrying content, reasoning, or tool-call deltas; ``None`` when the
    stream never surfaced one — bare metadata chunks never count),
    ``chunk_count``, and ``elapsed_ms`` — each scoped to THIS call's stream,
    so a truncation continuation archives its own facts. The signature stays
    positional-compatible: existing three-arg callers are unaffected.

    Idle watchdog: a generation that goes silent for
    ``settings.stream_idle_timeout_s`` (0 disables) is aborted with a
    ``StreamIdleTimeout`` — the bare ``async for`` blocked indefinitely on
    the 2026-10-06 mid-stream freeze, hanging the turn on an upstream that
    happened to resume only by luck. The window resets on every chunk, so
    a slow-but-alive generation never trips it.
    """
    timeout_s = float(getattr(_kernel_settings, "stream_idle_timeout_s", 0.0) or 0.0)
    repetition_guard = StreamRepetitionGuard(
        line_limit=int(getattr(_kernel_settings, "stream_repetition_line_limit", 64) or 0),
        window_chars=int(getattr(_kernel_settings, "stream_repetition_window_chars", 16384) or 0),
    )
    started = time.perf_counter()
    chunks: list[StreamedChunk] = []
    stream = stream_gateway_fn(completion_request)
    while True:
        try:
            next_chunk = stream.__anext__()
            chunk = (
                await asyncio.wait_for(next_chunk, timeout=timeout_s)
                if timeout_s > 0
                else await next_chunk
            )
        except StopAsyncIteration:
            elapsed = (time.perf_counter() - started) * 1000.0
            _stamp_stream_timings(timings, chunk_count=len(chunks), elapsed_ms=elapsed)
            return chunks, elapsed
        except TimeoutError as exc:
            # The generator is abandoned mid-``__anext__``; close it so the
            # gateway's finally-block (httpx response cleanup) still runs.
            with contextlib.suppress(Exception):
                await stream.aclose()
            _stamp_stream_timings(
                timings,
                chunk_count=len(chunks),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                timed_out=True,
            )
            raise StreamIdleTimeout(f"stream produced no chunk for {timeout_s:.0f}s") from exc
        _stamp_first_token(timings, chunk, started)
        chunks.append(chunk)
        if repetition_guard.observe(
            content=chunk.content,
            reasoning=chunk.reasoning_content,
        ):
            close = getattr(stream, "aclose", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    await close()
            elapsed = (time.perf_counter() - started) * 1000.0
            provider_chunk_count = len(chunks)
            chunks.append(StreamedChunk(finish_reason="repetition"))
            _stamp_stream_timings(
                timings,
                chunk_count=provider_chunk_count,
                elapsed_ms=elapsed,
            )
            if timings is not None:
                timings["repetition_detected"] = True
            return chunks, elapsed
        if on_delta is not None and (chunk.content or chunk.reasoning_content):
            await on_delta(chunk.content, chunk.reasoning_content)


def _truncation_retry_budget(
    *,
    base_request: CompletionRequest,
    effective_model_def: Any,
    effective_tools: list[dict[str, Any]] | None,
    tools_offered_this_turn: bool,
) -> tuple[CompletionRequest, int] | None:
    """Return the one-shot doubled-budget retry request for a truncation.

    Shared decision for all three truncation rescues (the streamed
    truncation, the tool-calls-stream fallback regeneration, and the
    non-streaming completion). A ``finish_reason='length'`` stop while
    tools were offered was cut mid-generation — quite possibly mid
    tool-call payload — so each path retries once at 2x, bounded by the
    model's context window. Returns ``None`` when the truncation is not
    rescuable (no tools offered, or the doubled budget cannot exceed the
    base — e.g. capped at the context window). Callers own the
    ``finish_reason`` read; this helper owns the budget math and the
    request clone. The math itself lives in ``kernel.model_budgets`` so
    pack operation rescues agree with the turn-loop rescues.
    """
    if not (effective_tools or tools_offered_this_turn):
        return None
    base_max_tokens = int(base_request.max_tokens or 0)
    retry_max_tokens = model_budgets._retry_budget_tokens(
        base_max_tokens=base_max_tokens,
        model_def=effective_model_def,
        context_budget=base_request.context_budget,
    )
    if retry_max_tokens <= base_max_tokens:
        return None
    return (
        model_budgets._replacement_retry_request(base_request, retry_max_tokens=retry_max_tokens),
        retry_max_tokens,
    )


# Reasoning-burnout completion diagnostics: the predicates and the numeric
# guard live in ``kernel.model_budgets`` (shared with pack operation
# rescues); the private names here keep the turn-runner call sites and the
# existing tests reading their historical shape.
_is_reasoning_burnout_completion = model_budgets._is_reasoning_burnout_completion


#: A reasoning-burnout completion must have consumed at least this share of
#: its per-call budget on the one visible proxy (completion tokens) before
#: the retry fires — a cheap empty completion is a yield, not a lost write.
#: The constant moved to ``kernel.model_budgets``; this alias keeps the
#: historical turn-runner name importable for tests.
_REASONING_BURNOUT_SHARE = model_budgets._REASONING_BURNOUT_SHARE


class StreamIdleTimeout(RuntimeError):
    """A streamed generation went silent past ``stream_idle_timeout_s``."""


def _archive_streamed_response(
    state: _TurnState | None,
    hooks: TurnHooks,
    model_def: Any,
    aggregated_result: Any,
    timings: dict[str, Any],
) -> None:
    """Archive one streamed call's response with its streaming facts.

    ``timings`` is the out-param ``_collect_stream`` filled for THIS
    call's stream, so the truncation continuations and the tool-call
    fallback each archive their own facts (Spec: MODEL-CALL-ARCHIVE §2,
    streaming path only; ``None`` facts when not streamed).
    """
    _record_response_snapshot(
        state=state,
        hooks=hooks,
        completion=aggregated_result,
        model_def=model_def,
        elapsed_ms=float(timings.get("elapsed_ms", 0.0) or 0.0),
        streamed=True,
        time_to_first_token_ms=timings.get("time_to_first_token_ms"),
        chunk_count=timings.get("chunk_count"),
    )


def _archive_fallback_call_response(
    *,
    result: Any,
    state: _TurnState | None,
    hooks: TurnHooks,
    model_def: Any,
    outcome: str = "ok",
    elapsed_ms: float = 0.0,
    error: BaseException | None = None,
) -> None:
    """Archive one non-streamed fallback call's response at its boundary."""
    _record_response_snapshot(
        state=state,
        hooks=hooks,
        completion=result,
        model_def=model_def,
        outcome=outcome,
        elapsed_ms=elapsed_ms,
        error=error,
    )


async def _streamed_gateway_completion(
    *,
    gateway: Any,
    hooks: TurnHooks,
    mode_id: str,
    effective_model_def: Any,
    effective_tools: list[dict[str, Any]] | None,
    completion_request: CompletionRequest,
    complete_started: float,
    log: logging.Logger,
    tools_offered_this_turn: bool = False,
    state: _TurnState | None = None,
    request_snapshot: dict[str, Any] | None = None,
) -> Any:
    """Stream one completion with tool-call fallback and a truncation rescue.

    v1: stream tokens to the host. When the stream indicates tool_calls are
    needed (finish_reason='tool_calls'), fall back to the non-streaming
    complete() for that iteration to get the structured tool-call payload.

    Every extra call this function makes is recorded as its own call with its
    own ``attempt`` (Evidence Envelope §2), so the truncation retries and the
    tool-call fallback stop being invisible spend: ``truncation_continuation``
    for a rescue retry and ``stream_tool_fallback`` for the non-streaming
    regeneration. ``state`` is optional so the function stays callable without
    a turn state (tests and the audit-seam path pass none), in which case no
    call is recorded.
    """

    def _record_extra_call(attempt: str, request: CompletionRequest) -> str:
        """Record one extra call in this iteration and return its call id.

        The recorded call is also the turn's current call: the extra call is
        the one whose usage the iteration will report, so the identity the
        token row carries must be this one, not the iteration's first.
        """
        if state is None or request_snapshot is None:
            return ""
        return _record_request_snapshot(
            state,
            hooks,
            {**request_snapshot, "max_tokens": request.max_tokens},
            attempt=attempt,
        )

    stream_gateway_fn = getattr(gateway, "complete_stream", None)
    assert callable(stream_gateway_fn)  # guarded by the caller's complete_stream check
    on_delta = hooks.models.on_delta
    _archive_stream_response = partial(
        _archive_streamed_response, state, hooks, effective_model_def
    )

    primary_timings: dict[str, Any] = {}
    chunks, collect_ms = await _collect_stream(
        stream_gateway_fn, completion_request, on_delta, timings=primary_timings
    )
    stream_ms = collect_ms
    aggregated = _aggregate_streamed_chunks(chunks)
    fallback_request = completion_request
    # The primary call's boundary is here: the rescues below may supersede
    # ``aggregated``, but the truncated primary response is its own archive
    # pair (Spec acceptance: a rescue archives the truncated response and
    # the continuation as separate pairs).
    _archive_stream_response(aggregated, primary_timings)

    # Truncated-stream rescue retry: when tools were offered and
    # the stream stops by length, the generation was cut off
    # mid-generation — quite possibly mid tool-call payload (v1
    # streaming does not parse deltas, so a truncated payload is
    # indistinguishable from a narration-only completion and the
    # announced write is silently lost; the 2026-09-02
    # write-announcement loop: glm-5.2:cloud narrated "Writing
    # both files now" every turn while a multi-KB write_file
    # payload blew the 4096-token budget). Retry once with a
    # doubled budget (bounded by the model's context window)
    # before accepting the narration-only aggregate as final.
    #
    # Tools-stripped iterations (pending yield, forced final from the
    # router or lifecycle) still carry tools_offered_this_turn=True
    # because the model was working with tools earlier in the turn;
    # stripping tools from one iteration is a harness decision, not a
    # signal that the model had nowhere to dispatch. The rescue retries
    # those truncations too — the 2026-10-06 "unfinished turns" incident
    # (turns ending on a final-answer truncation with no tool calls).
    if aggregated.finish_reason == "length" and (effective_tools or tools_offered_this_turn):
        _retry = _truncation_retry_budget(
            base_request=completion_request,
            effective_model_def=effective_model_def,
            effective_tools=effective_tools,
            tools_offered_this_turn=tools_offered_this_turn,
        )
        if _retry is not None:
            fallback_request, retry_max_tokens = _retry
            log.warning(
                "stream truncated with tools offered; retrying once "
                "with higher max_tokens (mode=%s, model=%s, to=%d)",
                mode_id,
                getattr(effective_model_def, "model_id", ""),
                retry_max_tokens,
            )
            _record_extra_call(TRUNCATION_CONTINUATION_ATTEMPT, fallback_request)
            retry_timings: dict[str, Any] = {}
            retry_chunks, retry_ms = await _collect_stream(
                stream_gateway_fn, fallback_request, on_delta, timings=retry_timings
            )
            stream_ms += retry_ms
            aggregated = _aggregate_streamed_chunks(retry_chunks)
            _archive_stream_response(aggregated, retry_timings)

    # Reasoning-burnout rescue (the 2026-10-13 turn 789 stall): a stream
    # that ends ``stop`` with empty content, no streamed tool calls, and a
    # whole-budget reasoning aggregate got nowhere — same one-shot 2x retry
    # as the truncation rescue above. One shot per iteration: when the
    # ``length`` rescue above already ran, its retry result owns this
    # iteration (chaining a second stream at the same doubled budget
    # would re-spend twice with no headroom gained). The burnout predicate
    # needs usage to verify the burn; a stream without usage cannot prove
    # it, so the rescue stays dormant (matching the length path's
    # usage-free retry).
    if (
        fallback_request is completion_request
        and aggregated.finish_reason == "stop"
        and not aggregated.tool_calls
        and not aggregated.content.strip()
        and aggregated.reasoning_content.strip()
        and (effective_tools or tools_offered_this_turn)
        and aggregated.usage is not None
        and (aggregated.usage.completion_tokens or 0)
        >= completion_request.max_tokens * _REASONING_BURNOUT_SHARE
    ):
        _retry = _truncation_retry_budget(
            base_request=completion_request,
            effective_model_def=effective_model_def,
            effective_tools=effective_tools,
            tools_offered_this_turn=tools_offered_this_turn,
        )
        if _retry is not None:
            fallback_request, retry_max_tokens = _retry
            log.warning(
                "stream burned its completion budget on reasoning without "
                "dispatching a tool call; retrying once with higher "
                "max_tokens (mode=%s, model=%s, to=%d)",
                mode_id,
                getattr(effective_model_def, "model_id", ""),
                retry_max_tokens,
            )
            _record_extra_call(TRUNCATION_CONTINUATION_ATTEMPT, fallback_request)
            burnout_timings: dict[str, Any] = {}
            burnout_chunks, burnout_ms = await _collect_stream(
                stream_gateway_fn, fallback_request, on_delta, timings=burnout_timings
            )
            stream_ms += burnout_ms
            aggregated = _aggregate_streamed_chunks(burnout_chunks)
            _archive_stream_response(aggregated, burnout_timings)
    _archive_fallback_response = partial(
        _archive_fallback_call_response,
        state=state,
        hooks=hooks,
        model_def=effective_model_def,
    )

    if aggregated.finish_reason == "tool_calls" and not aggregated.tool_calls:
        # Fall back to non-streaming for the structured tool-call payload.
        # A ``tool_calls`` finish WITH streamed deltas dispatches directly
        # off the aggregated stream (the regeneration was a measured 1.21x
        # tax on every tool-call iteration). Backends that signal
        # ``tool_calls`` without deltas (v1 transports that strip
        # ``delta.tool_calls``) keep the regeneration path with its
        # truncation rescue (the 2026-10-08 "ran out without doing
        # anything" incident).
        _record_extra_call(STREAM_TOOL_FALLBACK_ATTEMPT, fallback_request)
        completion = await _rescue_truncated_fallback_completion(
            gateway=gateway,
            fallback_request=fallback_request,
            mode_id=mode_id,
            effective_model_def=effective_model_def,
            effective_tools=effective_tools,
            tools_offered_this_turn=tools_offered_this_turn,
            log=log,
            record_call=_record_extra_call,
            archive_response=_archive_fallback_response,
        )
    else:
        # Build a completion-like object from the aggregated stream
        completion = StreamedCompletionAdapter(aggregated)
        if not aggregated.usage:
            # The stream carried no usage; stamp measured duration so
            # duration_ms survives the flip for time-billed providers.
            completion.duration_ms = stream_ms
    return completion


async def _rescue_truncated_fallback_completion(
    *,
    gateway: Any,
    fallback_request: CompletionRequest,
    mode_id: str,
    effective_model_def: Any,
    effective_tools: list[dict[str, Any]] | None,
    tools_offered_this_turn: bool,
    log: logging.Logger,
    record_call: Callable[[str, CompletionRequest], str] | None = None,
    archive_response: Callable[..., None] | None = None,
) -> Any:
    """Non-streaming fallback for a tool_calls stream, with truncation rescue.

    v1 streaming does not parse tool-call deltas, so a stream ending
    ``finish_reason='tool_calls'`` regenerates via the non-streaming
    ``complete()`` to get the structured payload. That regeneration is a
    fresh generation — a reasoning model can re-deliberate past the
    budget and stop at ``length`` before emitting the payload (the
    2026-10-08 "ran out without doing anything" incident: glm-5.3:cloud
    in coding_execute burned 16384 tokens on a degenerate reasoning loop,
    the turn aborted with the token-cap wrapper, three turns in a row).
    Both sibling paths (the truncated-stream rescue above and the
    non-streaming rescue below) retry a truncation at 2x; the fallback
    regenerated with no rescue. Same predicate, same one-shot doubled
    budget (context-window-capped).
    """
    fallback_started = time.perf_counter()
    completion = await _complete_and_archive(
        gateway, fallback_request, archive_response=archive_response, started=fallback_started
    )
    if completion.duration_ms <= 0.0:
        completion.duration_ms = (time.perf_counter() - fallback_started) * 1000.0
    if getattr(
        completion, "finish_reason", None
    ) != "length" and not _is_reasoning_burnout_completion(
        completion, base_max_tokens=fallback_request.max_tokens or 0
    ):
        return completion
    _retry = _truncation_retry_budget(
        base_request=fallback_request,
        effective_model_def=effective_model_def,
        effective_tools=effective_tools,
        tools_offered_this_turn=tools_offered_this_turn,
    )
    if _retry is None:
        return completion
    retry_request, retry_max_tokens = _retry
    if getattr(completion, "finish_reason", None) == "length":
        log.warning(
            "truncated fallback after tool_calls stream; retrying "
            "once with higher max_tokens (mode=%s, model=%s, to=%d)",
            mode_id,
            getattr(effective_model_def, "model_id", ""),
            retry_max_tokens,
        )
    else:
        log.warning(
            "fallback after tool_calls stream burned its completion "
            "budget on reasoning without dispatching a tool call; "
            "retrying once with higher max_tokens (mode=%s, model=%s, to=%d)",
            mode_id,
            getattr(effective_model_def, "model_id", ""),
            retry_max_tokens,
        )
    retry_started = time.perf_counter()
    if record_call is not None:
        # The retry is a second model call inside this iteration. It is
        # recorded so the token row that reports its spend names THIS call
        # rather than the fallback's request.
        record_call(TRUNCATION_CONTINUATION_ATTEMPT, retry_request)
    completion = await _complete_and_archive(
        gateway, retry_request, archive_response=archive_response, started=retry_started
    )
    if completion.duration_ms <= 0.0:
        completion.duration_ms = (time.perf_counter() - retry_started) * 1000.0
    return completion


async def _nonstreamed_gateway_completion(
    *,
    gateway: Any,
    mode_id: str,
    effective_model_def: Any,
    effective_tools: list[dict[str, Any]] | None,
    completion_request: CompletionRequest,
    complete_started: float,
    log: logging.Logger,
    tools_offered_this_turn: bool = False,
    record_call: Callable[[str, CompletionRequest], str] | None = None,
    archive_response: Callable[..., None] | None = None,
) -> Any:
    """Complete non-streaming with a one-shot doubled-budget truncation rescue.

    Truncated-completion rescue (non-streaming path): mirrors the streaming
    rescue. A completion that stopped at ``length`` while tools were offered
    was cut mid-generation — quite possibly mid tool-call payload (the
    2026-09-19 narration-loop incident: `lisa once` runs streaming="none",
    so its turn-loop completions took this path; Ollama bills a reasoning
    model's chain-of-thought against max_tokens, the deliberation + multi-KB
    write payload exceeded the budget, and the truncated narration half was
    accepted as the final answer while the announced write never dispatched).
    Retry once with a doubled budget (bounded by the model's context window)
    before accepting the truncated completion as final.
    """
    completion = await _complete_and_archive(
        gateway, completion_request, archive_response=archive_response, started=complete_started
    )
    # Same predicate as the streaming rescue: a truncated stripped-tools
    # completion is still a write the model was building. The 2026-10-06
    # "unfinished turns" incidents ended blocked turns on this path. The
    # reasoning-burnout twin (clean stop, whole budget on thinking, no
    # tool call — the 2026-10-13 turn 789 stall) retries the same way.
    _burnout = not getattr(completion, "content", "") and _is_reasoning_burnout_completion(
        completion, base_max_tokens=completion_request.max_tokens or 0
    )
    if getattr(completion, "finish_reason", None) == "length" or _burnout:
        _retry = _truncation_retry_budget(
            base_request=completion_request,
            effective_model_def=effective_model_def,
            effective_tools=effective_tools,
            tools_offered_this_turn=tools_offered_this_turn,
        )
        if _retry is not None:
            retry_request, retry_max_tokens = _retry
            if _burnout:
                log.warning(
                    "non-streaming completion burned its completion "
                    "budget on reasoning without dispatching a tool "
                    "call; retrying once with higher max_tokens "
                    "(mode=%s, model=%s, to=%d)",
                    mode_id,
                    getattr(effective_model_def, "model_id", ""),
                    retry_max_tokens,
                )
            else:
                log.warning(
                    "non-streaming completion truncated with tools "
                    "offered; retrying once with higher max_tokens "
                    "(mode=%s, model=%s, to=%d)",
                    mode_id,
                    getattr(effective_model_def, "model_id", ""),
                    retry_max_tokens,
                )
            retry_started = time.perf_counter()
            if record_call is not None:
                # The retry is a second model call inside this iteration. It
                # is recorded so the token row that reports its spend names
                # THIS call rather than the iteration's first.
                record_call(TRUNCATION_CONTINUATION_ATTEMPT, retry_request)
            completion = await _complete_and_archive(
                gateway, retry_request, archive_response=archive_response, started=retry_started
            )
            if completion.duration_ms <= 0.0:
                completion.duration_ms = (time.perf_counter() - retry_started) * 1000.0
    if completion.duration_ms <= 0.0:
        completion.duration_ms = (time.perf_counter() - complete_started) * 1000.0
    return completion


def _count_resident_request(
    request: CompletionRequest, *, state: _TurnState, hooks: TurnHooks
) -> RequestTokenCount:
    counted = (hooks.models.count_request_tokens or estimate_request_tokens)(request)
    key = (
        f"{getattr(request.model_def, 'provider', '')}:{getattr(request.model_def, 'model_id', '')}"
    )
    scale = state.request_token_scales.get(key, 1.0)
    return RequestTokenCount(
        tokens=ceil(counted.tokens * scale),
        method=f"{counted.method};observed_scale={scale:.4f}",
    )


def _audit_request_context(
    completion: Any, *, request: CompletionRequest, state: _TurnState, log: logging.Logger
) -> Any:
    budget = request.context_budget
    if budget is None:
        return completion
    observed = _extract_completion_usage(completion).prompt_tokens or 0
    key = f"{getattr(request.model_def, 'provider', '')}:{request.model_def.model_id}"
    if observed > budget.input_tokens > 0:
        state.request_token_scales[key] = (
            state.request_token_scales.get(key, 1.0) * observed / budget.input_tokens
        )
        log.warning(
            "context token count underestimated input: model=%s counted=%d observed=%d method=%s",
            key,
            budget.input_tokens,
            observed,
            budget.counting_method,
        )
    log.info(
        "request context: model=%s window=%d input=%d observed=%d output=%d margin=%d reduced=%s",
        key,
        budget.window_tokens,
        budget.input_tokens,
        observed,
        request.max_tokens,
        budget.margin_tokens,
        budget.reduced,
    )
    return completion


def _project_provider_messages(
    state: _TurnState,
    hooks: TurnHooks,
    messages: list[dict[str, Any]],
    model_def: Any,
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 0,
) -> list[dict[str, Any]]:
    projector = hooks.context.project_messages
    if (
        state.provider_messages
        and state.provider_messages[0] == messages[0]
        and state.projected_message_count <= len(messages)
    ):
        projection_input = [
            *state.provider_messages,
            *messages[state.projected_message_count :],
        ]
        projection_input[0] = messages[0]
    else:
        projection_input = messages
    request = CompletionRequest(
        messages=projection_input,
        model_def=model_def,
        max_tokens=max_tokens,
        temperature=0.4,
        tools=tools,
    )
    fitted = fit_request_context(
        request,
        (
            lambda source, *, budget_bytes: projector(
                source, hooks.identity.task_id, budget_bytes=budget_bytes
            )
        )
        if projector
        else None,
        partial(_count_resident_request, state=state, hooks=hooks),
    )
    projected = fitted.messages
    state.request_context_budget = fitted.context_budget
    state.provider_messages = copy.deepcopy(projected)
    state.projected_message_count = len(messages)
    return projected


def _prompt_cache_key(hooks: TurnHooks) -> str:
    """One opaque key per conversation so its calls share a provider cache.

    Mode changes alter the prompt after the shared harness prefix, so the
    key deliberately omits the mode: the same machine keeps the shared part.
    """
    identity = hooks.identity
    scope = f"{identity.workspace_id}:{identity.principal_key}:{identity.conversation_id}"
    return "lisa-" + hashlib.sha256(scope.encode("utf-8")).hexdigest()[:32]


def _record_request_snapshot(
    state: _TurnState,
    hooks: TurnHooks,
    snapshot: dict[str, Any],
    attempt: str = PRIMARY_ATTEMPT,
) -> str:
    """Record one model request and return the ``call_id`` minted for it.

    This is the single point where a model call becomes addressable. Every
    gateway call site routes through here \u2014 the iteration's primary call and
    each extra call inside that same iteration (the streaming tool-call
    fallback, the truncation continuation, and the provider retry) \u2014 so a turn
    that made three calls in one iteration records three entries instead of
    one. Before this, ``turn_input.calls`` held ``{iteration, ref}``, so those
    calls were indistinguishable and the extra spend could not be attributed.

    ``attempt`` defaults to ``primary`` because most sites are the iteration's
    first call; the extra-call sites pass their own reason. The entry carries
    ``call_id`` and ``attempt`` alongside ``iteration`` and ``ref``, so the
    token ledger, the decision row, and the transcript name the same call.

    The minted id is returned and also stashed on ``state`` as the call in
    flight, so a publisher downstream of the call can stamp it without
    threading the id through every signature. Each call gets a fresh id even
    when two calls share a request shape: identity is per call, not per shape.
    The unrecorded case keeps the snapshot's own shape. With no
    ``record_request`` hook there is no ``r<sha256>`` ref to store, so the entry
    *is* the request snapshot plus the call identity. Nesting the request under
    ``ref`` there would break every reader that reads
    ``model_requests[0]["messages"]``, and the transcript is a reader.
    """
    call_id = mint_call_id()
    ref: str | None = None
    if hooks.models.record_request is not None:
        ref = hooks.models.record_request(snapshot)
        entry: dict[str, Any] = {
            "call_id": call_id,
            "iteration": state.iteration,
            "attempt": attempt,
            "ref": ref,
        }
    else:
        entry = copy.deepcopy(snapshot)
        entry["call_id"] = call_id
        entry["iteration"] = state.iteration
        entry["attempt"] = attempt
    state.model_requests.append(entry)
    state.current_call_id = call_id
    state.current_call_attempt = attempt
    state.current_call_ref = ref or ""
    state.current_call_entry = entry
    return call_id


# ── Response recording (Spec: MODEL-CALL-ARCHIVE) ────────────────────────


def _record_response_snapshot(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    state: _TurnState | None,
    hooks: TurnHooks,
    completion: Any,
    model_def: Any = None,
    outcome: str = "ok",
    elapsed_ms: float = 0.0,
    streamed: bool = False,
    time_to_first_token_ms: float | None = None,
    chunk_count: int | None = None,
    error: BaseException | None = None,
) -> None:
    """Archive one model call's response next to its request (Spec §§1-3).

    The call's request entry was staged on ``state.current_call_entry`` by
    ``_record_request_snapshot``; this consumes it and stamps its
    ``response_ref`` in place, so the ``turn_input.calls`` entry the host
    persists names both halves of the archive. Exactly one recording happens
    per call: each call site records at its own completion boundary, and the
    graceful-expiry handlers in ``_iteration_completion_or_expiry`` consume
    whatever entry the in-flight call had staged when no boundary fired.
    ``None`` ``response_ref`` (no hook, or a recording failure) is the
    countable archive gap a reader reports — unknown, never fabricated.

    Non-``ok`` calls are recorded too: a wall-budget expiry or a silent
    stream is exactly the call an operator needs to see. Duration reads the
    completion's own ``duration_ms`` when the gateway measured it, falling
    back to the site's elapsed measurement. Streaming facts land only on the
    streaming path.
    """
    if state is None:
        return
    entry = state.current_call_entry
    if entry is None:
        return
    state.current_call_entry = None
    duration_ms = (
        (getattr(completion, "duration_ms", 0.0) or 0.0) if completion is not None else 0.0
    )
    snapshot: dict[str, Any] = {
        "call_id": entry.get("call_id") or None,
        "attempt": entry.get("attempt") or None,
        "iteration": entry.get("iteration"),
        "request_ref": entry.get("ref") or None,
        "outcome": outcome,
        "content": getattr(completion, "content", "") if completion is not None else "",
        "tool_calls": copy.deepcopy(getattr(completion, "tool_calls", None) or [])
        if completion is not None
        else [],
        "reasoning_content": getattr(completion, "reasoning_content", "")
        if completion is not None
        else "",
        "finish_reason": getattr(completion, "finish_reason", None)
        if completion is not None
        else None,
        "truncated": getattr(completion, "truncated", None) if completion is not None else None,
        "continuation": continuation_snapshot(
            getattr(completion, "continuation", None) if completion is not None else None
        ),
        "provider": str(getattr(model_def, "provider", "") or ""),
        "model_id": str(getattr(model_def, "model_id", "") or ""),
        "provider_request_id": (getattr(completion, "request_id", None) or None)
        if completion is not None
        else None,
        "usage": response_usage_snapshot(
            getattr(completion, "usage", None) if completion is not None else None
        ),
        "duration_ms": duration_ms or elapsed_ms,
        "streamed": streamed,
        "time_to_first_token_ms": time_to_first_token_ms,
        "chunk_count": chunk_count,
    }
    if outcome != "ok":
        snapshot["error"] = (
            call_error_payload(error) if error is not None else {"class": outcome, "message": ""}
        )
    response_ref: str | None = None
    recorder = hooks.models.record_response
    if recorder is not None:
        try:
            response_ref = recorder(snapshot)
        except Exception:  # pylint: disable=broad-except
            # Spec §1: a recording failure logs a WARNING and the call
            # proceeds unrecorded — the same posture as request recording.
            logging.getLogger(__name__).warning(
                "model call %s: response recording failed; leaving archive gap",
                snapshot["call_id"] or "",
                exc_info=True,
            )
    entry["response_ref"] = response_ref


def _record_unarchived_call(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    outcome: str,
    error: BaseException | None = None,
) -> None:
    """Archive the in-flight call whose boundary never fired (Spec §2).

    The graceful-expiry handlers in ``_iteration_completion_or_expiry``
    call this when the wall deadline or a silent stream killed the call
    mid-flight: the staged entry still names the call in flight, so the
    pair records with ``outcome`` and no content. No-op when no entry is
    staged (the call already archived at its own boundary). Non-quota
    gateway failures pass through here too before re-raising.
    """
    _record_response_snapshot(
        state=state,
        hooks=hooks,
        completion=None,
        model_def=getattr(state, "effective_model", None),
        outcome=outcome,
        error=error,
    )


async def _iteration_completion_or_expiry(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    max_tool_iterations: int,
    messages: list[dict[str, Any]],
    effective_model_def: Any,
    effective_tools: list[dict[str, Any]] | None,
    sys_segments: SystemPromptSegments,
    mode_budget_tokens: int,
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    log: logging.Logger,
    tools_offered_this_turn: bool = False,
    turn_budget: TurnBudget | None = None,
    turn_start_mono: float | None = None,
) -> Any:
    """Run the iteration's model call, flagging budget/stream expiry on state.

    When the turn's wall budget kills the in-flight call, sets
    ``state.wall_budget_expired`` (the loop's ``while`` condition breaks on
    it) and returns ``None``; the caller must not record a completion.
    When the provider stream goes silent past ``stream_idle_timeout_s``,
    the ``StreamIdleTimeout`` is caught here too: the loop finalizes with
    the receipts earlier iterations captured instead of the timeout
    escaping ``run_turn`` as an unstructured error that the host renders
    as "Turn failed" and discards — the discard left no thread entry, so
    the next turn's model had no record of any of the lost turn's work
    (the 2026-10-26 14:20 incident: 57 iterations of receipts erased, the
    operator's mid-turn work invisible to the follow-up turn because the
    thread jumped from turn 994 to turn 995 with nothing persisted
    between). Marked on ``state.stream_stalled`` (distinct from
    ``wall_budget_expired``) so the finalization content can name the real
    cause honestly.
    A non-budget, non-stream-stall, non-quota failure still propagates.
    """
    try:
        return await _model_completion_for_iteration(
            state=state,
            hooks=hooks,
            mode_id=mode_id,
            query=query,
            max_tool_iterations=max_tool_iterations,
            messages=messages,
            effective_model_def=effective_model_def,
            effective_tools=effective_tools,
            sys_segments=sys_segments,
            mode_budget_tokens=mode_budget_tokens,
            emit_stage=emit_stage,
            log=log,
            tools_offered_this_turn=tools_offered_this_turn,
            turn_budget=turn_budget,
            turn_start_mono=turn_start_mono,
        )
    except TimeoutError as exc:
        log.warning(
            "turn wall budget expired mid-model-call "
            "(mode=%s, iteration=%d); finalizing with partial work",
            mode_id,
            state.iteration,
        )
        _record_unarchived_call(state=state, hooks=hooks, outcome="wall_budget_expired", error=exc)
        state.wall_budget_expired = True
        return None
    except StreamIdleTimeout as exc:
        # The stream watchdog fired mid-iteration. Finalize with partial
        # work — same graceful path as the wall-budget expiry above —
        # instead of letting the RuntimeError escape run_turn and lose the
        # whole turn (receipts, transcript, thread entry).
        log.warning(
            "provider stream went silent past stream_idle_timeout_s "
            "(mode=%s, iteration=%d); finalizing with partial work",
            mode_id,
            state.iteration,
        )
        _record_unarchived_call(state=state, hooks=hooks, outcome="stream_idle_timeout", error=exc)
        state.stream_stalled = True
        state.stream_stall_detail = str(exc)
        return None
    except ProviderGatewayError as exc:
        if exc.status_code != _QUOTA_STATUS_CODE:
            # Non-quota provider failures keep the historical contract:
            # they propagate and the host's handler reports them. The call
            # still archives its error pair first (Spec §2).
            _record_unarchived_call(state=state, hooks=hooks, outcome="error", error=exc)
            raise
        # The provider refused the call with a quota/rate failure. Not
        # retried here (the gateway client already retried — 429 is in
        # ``_TRANSIENT_STATUS_CODES`` — and a session quota stays
        # exhausted), and not allowed to escape: finalize with the
        # receipts earlier iterations captured, same graceful path as the
        # wall-budget and stream-stall expiries (the 2026-10-31 00:48
        # incident: the 429 escaped ``run_turn`` whole and the turn's
        # receipts evaporated with no thread entry).
        log.warning(
            "provider quota/rate limit refused the model call "
            "(mode=%s, iteration=%d, provider=%s, model=%s); finalizing with partial work",
            mode_id,
            state.iteration,
            exc.provider,
            exc.model_id,
        )
        state.provider_quota_exhausted = True
        state.provider_quota_detail = f"{exc.provider}:{exc.model_id} — {exc.message}"
        _record_unarchived_call(state=state, hooks=hooks, outcome="error", error=exc)
        return None


async def _model_completion_for_iteration(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    max_tool_iterations: int,
    messages: list[dict[str, Any]],
    effective_model_def: Any,
    effective_tools: list[dict[str, Any]] | None,
    sys_segments: SystemPromptSegments,
    mode_budget_tokens: int,
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    log: logging.Logger,
    tools_offered_this_turn: bool = False,
    turn_budget: TurnBudget | None = None,
    turn_start_mono: float | None = None,
) -> Any:
    """Produce this iteration's completion: planned-handoff synthesis or gateway call.

    When a planned handoff is pending, synthesizes the ``transition_stage``
    tool call deterministically (no model call). Otherwise emits the
    ``model_call`` stage event and routes the completion through
    ``ContextSeams.provider_gateways`` (streaming with tool-call fallback,
    non-streaming otherwise), each with a one-shot doubled-budget truncation
    rescue. Raises ``NotImplementedError`` when no gateway is wired for the
    resolved provider. Returns the completion object.
    """
    # ── Kernel-driven planned handoff synthesis ───────────────────
    # When a planner action mode's entry op (e.g. ``plan_workflow``)
    # returned a ``target_stage_id`` during the previous iteration's
    # mid-turn handoff, the kernel drives the next handoff itself
    # instead of calling the model. The model in ``plan`` mode
    # reliably stops after planning (the 2026-07-28 stall), so we
    # synthesize a ``transition_stage`` tool call with the planned
    # target and dispatch it through the existing tool-dispatch path.
    # This mirrors the forced-fork synthesizer but fires
    # deterministically from the plan result. Clear the pending target
    # first so the synthesized call cannot re-enter this branch; if
    # the new handoff target is itself a planner, its own entry op
    # sets a fresh ``pending_planned_handoff`` for the next link.
    _planned_handoff_target = state.pending_planned_handoff
    state.pending_planned_handoff = ""
    if _planned_handoff_target:
        log.debug(
            "kernel synthesizing planned transition_stage target=%s (mode=%s, iteration=%d)",
            _planned_handoff_target,
            mode_id,
            state.iteration,
        )
        # Carry the active plan's first-step query as the
        # ``delegated_goal`` so the handoff context builder injects
        # it as ``## Your Current Task`` — the executor needs the
        # specific step it is running, not just the mode id. The
        # plan block itself is injected from the position's
        # ``plan_text`` in the handoff context builder.
        _synth_delegated_goal = ""
        try:
            _synth_pos = (
                hooks.workflow.workflow_position() if hooks.workflow.workflow_position else None
            )
        except Exception:
            _synth_pos = None
        if _synth_pos is not None and _synth_pos.current_step_id:
            _synth_step = _synth_pos.step_by_id(_synth_pos.current_step_id)
            if _synth_step and _synth_step.step_query:
                _synth_delegated_goal = _synth_step.step_query
        # The rationale must describe what actually happened. The kernel
        # synthesizes a real ``transition_stage`` call here, so claiming the
        # model "is not asked to call transition_stage" contradicted the very
        # call being dispatched and read as if no transition was occurring
        # (observed 2026-10-27T18:12Z). Name the synthesizer and its source.
        _synth_args: dict[str, Any] = {
            "target_stage_id": _planned_handoff_target,
            "rationale": (
                "Kernel-synthesized handoff to the next step of the active "
                "plan; the planner returned this target, so the kernel "
                "emits the transition_stage call itself."
            ),
        }
        if _synth_delegated_goal:
            _synth_args["delegated_goal"] = _synth_delegated_goal
        _synth_planned_call = {
            "id": f"planned_handoff_{state.iteration}",
            "type": "function",
            "function": {
                "name": _TRANSITION_TOOL_NAME,
                "arguments": json.dumps(_synth_args),
            },
        }
        return SimpleNamespace(
            content="",
            tool_calls=[_synth_planned_call],
            model=getattr(effective_model_def, "model_id", ""),
        )

    await emit_stage(
        "model_call",
        {
            "mode_id": mode_id,
            "model_id": getattr(effective_model_def, "model_id", ""),
            "provider": getattr(effective_model_def, "provider", ""),
            "reasoning_model": bool(getattr(effective_model_def, "reasoning_model", False)),
            "_state.iteration": state.iteration,
            "max_iterations": max_tool_iterations,
            "tool_calls_so_far": state.total_tool_calls,
            "tools_offered": bool(effective_tools),
        },
    )

    # ── Provider-gateway dispatch (single live completion path) ──
    # Every model call routes through ``ContextSeams.provider_gateways``.
    # A model call
    # with no gateway wired for the resolved provider fails with a
    # clear error (this is the error the ``provider_gateways``
    # docstring has always promised).
    _provider_gateways = hooks.context_seams.provider_gateways
    if _provider_gateways is None:
        raise NotImplementedError(
            "No provider gateway wired: TurnHooks.context_seams.provider_gateways "
            "is None. Wire a ProviderGatewayProvider (e.g. the SDK's, discovered "
            "via lisa.extensions.provider_gateways) into ContextSeams."
        )
    _provider_name = str(getattr(effective_model_def, "provider", "") or "")
    _gateway = _provider_gateways.gateway_for(_provider_name)
    if _gateway is None:
        raise NotImplementedError(
            f"No provider gateway registered for provider {_provider_name!r}. "
            f"Known to the active gateway provider: model "
            f"{getattr(effective_model_def, 'model_id', '')!r} cannot be completed."
        )
    completion_max_tokens = _effective_completion_max_tokens(
        effective_model_def, mode_budget_tokens=mode_budget_tokens
    )
    completion_request = CompletionRequest(
        messages=_project_provider_messages(
            state,
            hooks,
            messages,
            effective_model_def,
            tools=effective_tools,
            max_tokens=completion_max_tokens,
        ),
        model_def=effective_model_def,
        # Reasoning-aware budget: reasoning models bill their
        # chain-of-thought against ``max_tokens`` on some providers,
        # so the lean legacy 4096 starves the visible answer or the
        # tool-call payload (2026-09-02 empty-turn + 2026-09-17
        # meta-analysis incidents). The mode's declared
        # ``completion_budget_tokens`` tightens further
        # (BUDGET_SCOPES_RFC scope 2: min(mode, model, settings)).
        # See _effective_completion_max_tokens.
        max_tokens=(
            state.request_context_budget.completion_tokens if state.request_context_budget else 0
        ),
        temperature=0.4,
        tools=effective_tools,
        # Carry the typed segment view alongside ``messages`` so the
        # provider gateway can express the stable-vs-dynamic boundary
        # on the wire (Anthropic ``cache_control`` on the stable
        # prefix). Gateways that do not consume segments fall back to
        # flattening the system message from ``messages``, which is
        # byte-identical to the segment-flattened text.
        system_prompt_segments=sys_segments.as_segments_copy(),
        context_budget=state.request_context_budget,
        prompt_cache_key=_prompt_cache_key(hooks),
        # FIX-2: explicit call origin. Every in-turn gateway call — the
        # primary request and the ``dataclasses.replace`` clones the
        # truncation/stream-fallback rescues derive from it — carries
        # ``call_kind="turn"`` so a consumer that must distinguish call
        # origins (the replay gateway) routes on the recorded origin,
        # never on the request's shape (a zero-tool turn would otherwise
        # look like an auxiliary call).
        call_kind="turn",
    )
    snapshot = {
        "iteration": state.iteration,
        "messages": completion_request.messages,
        "tools": effective_tools,
        "model_id": getattr(effective_model_def, "model_id", ""),
        "provider": getattr(effective_model_def, "provider", ""),
        "reasoning_model": bool(getattr(effective_model_def, "reasoning_model", False)),
        "temperature": completion_request.temperature,
        "max_tokens": completion_request.max_tokens,
        "response_format": completion_request.response_format,
        "context_budget": asdict(completion_request.context_budget)
        if completion_request.context_budget
        else None,
    }
    _record_request_snapshot(state, hooks, snapshot)

    def _record_extra_call(attempt: str, request: CompletionRequest) -> str:
        """Record one extra call in this iteration and return its call id.

        The rescue paths make a second model call inside the iteration. It is
        recorded so the token row that reports its spend names THIS call
        rather than the iteration's first.
        """
        return _record_request_snapshot(
            state,
            hooks,
            {**snapshot, "max_tokens": request.max_tokens},
            attempt=attempt,
        )

    _archive_iteration_response = partial(
        _archive_fallback_call_response,
        state=state,
        hooks=hooks,
        model_def=effective_model_def,
    )

    _stream_gateway_fn = getattr(_gateway, "complete_stream", None)
    _complete_started = time.perf_counter()
    # Bound the whole in-iteration completion (stream + fallback + truncation
    # rescues) by the turn budget's remaining wall time so a slow iteration
    # observes its deadline mid-call (the 2026-10-21 delegate overrun: a 95s
    # reasoning call crossed the armed wall budget that boundary checks could
    # not see). ``None`` = no wall bound; a spent budget (0.0) fires
    # immediately and the loop finalizes gracefully.
    _iteration_wall_s = _remaining_wall_seconds(
        turn_budget=turn_budget,
        turn_start_mono=turn_start_mono if turn_start_mono is not None else time.monotonic(),
    )
    if hooks.models.complete_stream is not None and callable(_stream_gateway_fn):
        # ── Streaming path ──────────────────────────────────────
        # v1: stream tokens to the host. When the stream indicates
        # tool_calls are needed (finish_reason='tool_calls'), fall
        # back to the non-streaming complete() for that iteration to
        # get the structured tool-call payload. Live in
        # ``_streamed_gateway_completion`` (with the truncation
        # rescue and tool-call fallback).
        return _audit_request_context(
            await _bound_by_wall_deadline(
                _streamed_gateway_completion(
                    gateway=_gateway,
                    hooks=hooks,
                    mode_id=mode_id,
                    effective_model_def=effective_model_def,
                    effective_tools=effective_tools,
                    tools_offered_this_turn=tools_offered_this_turn,
                    completion_request=completion_request,
                    complete_started=_complete_started,
                    log=log,
                    state=state,
                    request_snapshot=snapshot,
                ),
                _iteration_wall_s,
            ),
            request=completion_request,
            state=state,
            log=log,
        )

    # ── Non-streaming path ──────────────────────────────────────
    # Live in ``_nonstreamed_gateway_completion`` (with the truncation
    # rescue).
    return _audit_request_context(
        await _bound_by_wall_deadline(
            _nonstreamed_gateway_completion(
                gateway=_gateway,
                mode_id=mode_id,
                effective_model_def=effective_model_def,
                effective_tools=effective_tools,
                tools_offered_this_turn=tools_offered_this_turn,
                completion_request=completion_request,
                complete_started=_complete_started,
                log=log,
                record_call=_record_extra_call,
                archive_response=_archive_iteration_response,
            ),
            _iteration_wall_s,
        ),
        request=completion_request,
        state=state,
        log=log,
    )


def _resolve_call_cost(
    *,
    effective_model_def: Any,
    usage: Any,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int | None,
    cache_creation_tokens: int | None,
) -> tuple[float | None, float | None]:
    """Return ``(canonical_cost_usd, provider_cost_usd)`` for one model call.

    ``canonical_cost_usd`` is the harness's own arithmetic, computed from the
    per-token rates the resolved model definition carries out of the
    manifest. Every host shares this number, so the CLI footer, ``/tokens``,
    and any pack reconciling spend all agree rather than each re-deriving
    pricing from a different copy of the manifest.

    ``provider_cost_usd`` is the provider's own reported charge
    (``usage.cost`` from OpenRouter), passed through untouched so a host or
    pack can compare the two. Cache-efficiency v2 honesty: ``None`` means
    the value is unknown — an unpriced model reports ``None``, never a
    fabricated ``0.0``. A genuine ``0.0`` survives only when a sourced
    rate is explicitly zero.
    """

    provider_cost = _nullable_float_fn(getattr(usage, "provider_cost_usd", None))
    canonical = _estimate_call_cost_usd_fn(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        cache_creation_tokens=cache_creation_tokens,
        # §4 sentinel cutover: None = the provider published no rate
        # (unknown). Passing the Optionals through keeps unknown distinct
        # from an explicit free 0.0 instead of collapsing both into 0.0 —
        # the estimator returns None for unknown-bearing calls.
        prompt_price=_nullable_float_fn(getattr(effective_model_def, "prompt_price", None)),
        completion_price=_nullable_float_fn(getattr(effective_model_def, "completion_price", None)),
        cache_read_price=_nullable_float_fn(getattr(effective_model_def, "cache_read_price", None)),
        cache_write_price=_nullable_float_fn(
            getattr(effective_model_def, "cache_write_price", None)
        ),
    )
    return canonical, provider_cost


def _strip_repetition_tool_calls(completion: Any) -> list[dict[str, Any]]:
    """Drop stitched tool calls when the stream stopped as repetitive."""
    if getattr(completion, "finish_reason", None) != "repetition":
        return getattr(completion, "tool_calls", None) or []
    if hasattr(completion, "tool_calls"):
        completion.tool_calls = []
    return []


async def _record_iteration_completion(  # noqa: C901  # linear usage/telemetry fold
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    max_tool_iterations: int,
    messages: list[dict[str, Any]],
    completion: Any,
    effective_model_def: Any,
    record_model_usage: Callable[..., None],
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    call_id: str = "",
    attempt: str = "",
    request_ref: str | None = None,
) -> dict[str, Any]:
    """Fold one iteration's completion into the turn: usage, telemetry, history.

    Extracts the completion usage into the turn accumulators on ``state``,
    records per-model/per-mode usage, publishes the durable per-call token
    telemetry, emits ``model_call_complete``, and appends the assistant
    message (visible text + tool calls + provenance) to ``messages``.
    Returns the usage fields as a dict for the caller's locals.

    ``call_id`` / ``attempt`` / ``request_ref`` name the model call this
    completion IS. They are passed in rather than read from ``state`` because
    one iteration can make several calls: the streaming tool-call fallback and
    the truncation rescues each issue their own request, and the call that
    produced the usage is the last one, not the iteration's first. Reading
    ``state.current_call_attempt`` at publish time named whichever call was
    recorded most recently, so a row could report a spend against an attempt
    that did not issue it. Empty / ``None`` means unknown, never a guess.
    """
    usage = _extract_completion_usage(completion)
    prompt_tokens = _nullable_int_fn(usage.prompt_tokens)
    completion_tokens = _nullable_int_fn(usage.completion_tokens)
    completion_total_tokens = _nullable_int_fn(usage.total_tokens)
    cached_tokens = _nullable_int_fn(usage.cached_tokens)
    reasoning_tokens = _nullable_int_fn(usage.reasoning_tokens)
    cache_creation_tokens = _nullable_int_fn(usage.cache_creation_tokens)
    duration_ms = _nullable_float_fn(usage.duration_ms)
    latency_ms = _nullable_int_fn(usage.latency_ms)
    cost_usd, provider_cost_usd = _resolve_call_cost(
        effective_model_def=effective_model_def,
        usage=usage,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        cache_creation_tokens=cache_creation_tokens,
    )
    # Operational accumulators stay total-based arithmetic (a ``None``
    # counter contributes 0 to turn/session math), while the durable event
    # above keeps ``None`` so unknown never masquerades as a measured zero.
    state.total_prompt_tokens += prompt_tokens or 0
    state.total_completion_tokens += completion_tokens or 0
    state.total_tokens += completion_total_tokens or 0
    state.total_cached_tokens += cached_tokens or 0
    state.total_reasoning_tokens += reasoning_tokens or 0
    state.total_cache_creation_tokens += cache_creation_tokens or 0
    state.total_duration_ms += duration_ms or 0.0
    state.total_latency_ms += latency_ms or 0
    # Anchor the intra-turn compaction estimator on the kernel's own
    # counted input tokens for this request (authoritative; includes
    # framing), so the governor's soft/hard thresholds are computed from
    # the same number the request fitter sized against.
    state.intra_turn_compaction_estimator.observe_request_tokens(
        state.request_context_budget.input_tokens
        if state.request_context_budget is not None
        else (prompt_tokens or 0)
    )
    proxy_telemetry = dict(usage.proxy_telemetry or {})
    if proxy_telemetry:
        # Sum the proxy's per-call counters across the turn so a footer can
        # report the turn's total compression saving. Keys the harness does
        # not recognise are still carried — a pack owns its own vocabulary.
        for key, value in proxy_telemetry.items():
            state.total_proxy_telemetry[key] = state.total_proxy_telemetry.get(key, 0) + value
    record_model_usage(
        effective_model_def,
        p=prompt_tokens,
        c=completion_tokens,
        t=completion_total_tokens,
        ct=cached_tokens,
        rt=reasoning_tokens,
        cc=cache_creation_tokens,
        d=duration_ms,
        lat=latency_ms,
    )
    # Durable per-call token telemetry. The host subscribes its
    # TokenUsageTelemetryHandler to ``lisa.token_usage`` so every model
    # call survives process restarts (the /tokens lifetime view and the
    # introspection 24h summary read the resulting JSONL). Best-effort:
    # a publish failure never breaks the model-call path.
    _publish_token_usage_fn(
        hooks.context_seams.event_bus,
        _build_token_usage_event_fn(
            provider=str(getattr(effective_model_def, "provider", "") or ""),
            model_id=str(getattr(effective_model_def, "model_id", "") or ""),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=completion_total_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            cache_creation_tokens=cache_creation_tokens,
            duration_ms=duration_ms,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            provider_cost_usd=provider_cost_usd,
            proxy_telemetry=dict(proxy_telemetry) if proxy_telemetry else None,
            request_id=str(getattr(completion, "request_id", "") or ""),
            mode_id=mode_id,
            stage_id=str(getattr(state, "current_stage_id", "") or ""),
            turn_index=hooks.identity.turn_index,
            turn_id=hooks.identity.turn_id or None,
            # Call-level join keys (Evidence Envelope §2): this row names the
            # exact call it paid for, why that call happened, and the request
            # snapshot behind it. Without them two calls in one iteration were
            # indistinguishable and their spend could not be attributed.
            # ``getattr`` defaults because a caller may pass a partial state
            # stub (the provider-continuation seam does): an absent attribute is
            # unknown, not a crash on the telemetry path. The call identity
            # comes from the caller's own call, not from mutable turn state.
            call_id=call_id or None,
            iteration=getattr(state, "iteration", None),
            attempt=attempt or None,
            request_ref=request_ref,
            call_site="turn_loop",
            conversation_id=hooks.identity.conversation_id,
            user_slug=hooks.identity.user_slug,
            thread_store_slug=hooks.identity.thread_store_slug,
            surface_id=str(hooks.identity.surface_id or ""),
            metric_origins=dict(getattr(usage, "metric_origins", None) or {}),
            effective_model_data_source=(
                str(x)
                if (x := getattr(effective_model_def, "effective_model_data_source", None))
                else None
            ),
            effective_model_data_version=(
                str(x)
                if (x := getattr(effective_model_def, "effective_model_data_version", None))
                else None
            ),
        ),
    )

    await emit_stage(
        "model_call_complete",
        {
            "mode_id": mode_id,
            "model_id": getattr(effective_model_def, "model_id", ""),
            "reasoning_model": bool(getattr(effective_model_def, "reasoning_model", False)),
            "_state.iteration": state.iteration,
            "max_iterations": max_tool_iterations,
            "tool_calls": len(getattr(completion, "tool_calls", None) or []),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "_state.total_tokens": completion_total_tokens,
            # Cache sub-counters ride the stage payload so transports can
            # report the billed basis rather than the context walk. Without
            # them a transport can only see the walk, which reads up to 30x
            # the billable figure on a cache-heavy agentic turn.
            "cached_tokens": cached_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            # Canonical cost (harness arithmetic) plus the provider's own
            # reported charge when it published one, so a footer can show
            # the authoritative figure and a pack can reconcile the two.
            "cost_usd": cost_usd,
            "provider_cost_usd": provider_cost_usd,
            # Per-call counters the serving proxy declared on its response
            # headers (compression savings and friends). Empty when no proxy
            # is in the path, so a transport can treat presence as "a proxy
            # did something on this call".
            "proxy_telemetry": proxy_telemetry,
            "duration_ms": duration_ms,
        },
    )

    assistant_msg: dict[str, Any] = {"role": "assistant"}
    # Use the canonical extractor so a reasoning model that put its
    # answer in ``reasoning_content`` (empty ``content``) still records
    # the visible text in the message history for subsequent iterations.
    _assistant_text = completion_content(completion)
    if _assistant_text:
        assistant_msg["content"] = _assistant_text
    tool_calls = _strip_repetition_tool_calls(completion)
    if tool_calls:
        assistant_msg["tool_calls"] = tool_calls
    if hasattr(completion, "model"):
        assistant_msg["extra"] = {
            "provenance": {"source": "observed", "model": getattr(completion, "model", "")}
        }
    continuation = getattr(completion, "continuation", None)
    if continuation is not None:
        assistant_msg["provider_continuation"] = asdict(continuation)
    messages.append(assistant_msg)
    # ── Intra-turn governor: breaker + hard ceiling ──────────────
    # One-way output circuit-breaker: the FIRST mid-turn
    # ``finish_reason='length'`` trips it for the rest of the turn.
    # A context-starved model cannot keep a behavioral rule (turn 1116
    # made ~90 hallucinated calls after its first truncation), so the
    # enforcement is the loop itself: ``finish_now`` strips tools at the
    # next dispatch boundary and the turn ends with a clean final
    # completion instead of retry floods. The hard ceiling forces the
    # same clean finish. No mid-dispatch loop-break adapter is required.
    cfg = state.intra_turn_compaction
    if cfg.enabled:
        if not state.truncation_tripped and getattr(completion, "finish_reason", None) == "length":
            state.truncation_tripped = True
            _intra_turn_log.warning(
                "intra-turn compaction: output truncation observed "
                "(mode=%s, iteration=%d); circuit-breaker tripped for the "
                "rest of the turn",
                mode_id,
                state.iteration,
            )
        if state.truncation_tripped or hard_ceiling_stop_reason(state=state):
            if not cfg.finish_now:
                _intra_turn_log.warning(
                    "intra-turn compaction: forcing clean turn end at the "
                    "next dispatch boundary (mode=%s, estimate=%d)",
                    mode_id,
                    state.intra_turn_compaction_estimator.estimate(),
                )
            cfg.finish_now = True
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "completion_total_tokens": completion_total_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_creation_tokens": cache_creation_tokens,
        "duration_ms": duration_ms,
        "latency_ms": latency_ms,
        "assistant_msg": assistant_msg,
        "tool_calls": tool_calls,
    }


def _synthesize_empty_completion_call(
    *,
    hooks: TurnHooks,
    state: _TurnState,
    mode_id: str,
    query: str,
    completion: Any,
    assistant_msg: dict[str, Any],
    pre_handoff_text: str,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    log: logging.Logger,
) -> tuple[list[dict[str, Any]], bool, str]:
    """Synthesize the forced/work tool call for an empty-completion iteration.

    The model returned no tool calls while a deterministic routing decision
    (``forced_action``) or a do-the-work backstop (``forced_work_tool``) is
    pending. Synthesizes the expected call and dispatches it on this
    iteration instead of accepting the empty turn (the 2026-07-27 fork
    incident; the 2026-08-07 chained-pipeline stall). One synth site for
    both shapes (Phase 5). Returns ``(tool_calls, synthesized, pre_handoff_text)``
    — ``([] , False, pre_handoff_text)`` when nothing is pending.
    """
    if getattr(completion, "finish_reason", None) == "repetition":
        return [], False, pre_handoff_text

    if state.forced_action:
        _fa = state.forced_action
        log.warning(
            "model returned no tool calls with a forced %s "
            "pending (mode=%s, iteration=%d); kernel synthesizing "
            "targets=%s",
            _fa.kind,
            mode_id,
            state.iteration,
            _fa.targets,
        )
        _publish_routing_forced(
            hooks=hooks,
            state=state,
            mode_id=mode_id,
            forced_kind=_fa.kind,
            forced_targets=list(_fa.targets),
            non_compliant_dispatches=_fa.non_compliant_dispatches,
            trigger="empty_completion",
            log=log,
        )
        if _fa.kind == "fork":
            _forced_arguments: dict[str, Any] = {
                "targets": [{"mode_id": mid, "query": query} for mid in _fa.targets],
            }
        else:
            _forced_arguments = {
                "target_stage_id": _fa.targets[0],
                "rationale": (
                    "Kernel-forced transition handoff: the "
                    "model returned no tool calls after the "
                    "routing hint named a target."
                ),
            }
        synth_call = {
            "id": f"forced_{_fa.kind}_empty_{state.iteration}",
            "type": "function",
            "function": {
                "name": _fa.expected_tool,
                "arguments": json.dumps(_forced_arguments),
            },
        }
        # Append the synthesized tool call to the last assistant
        # message (which had no tool_calls) so the tool result
        # message we attach below stays well-formed.
        assistant_msg["tool_calls"] = [synth_call]
        state.forced_action = None
        # Capture the model's visible text before the forced
        # transition overwrites ``content`` on the next iteration.
        # Only capture for transition handoffs (not forks — fork
        # children produce their own responses), only when the
        # model actually produced visible text, only from the
        # FIRST forced transition in the turn (subsequent forced
        # transitions in a chained-routing sequence are
        # intermediate steps where the model's text is typically
        # a routing acknowledgment, not substantive content), and
        # NOT when fork results are present (the post-fork
        # synthesis is the model's final answer, not pre-handoff
        # content that needs to be preserved separately).
        if _fa.kind == "transition" and not pre_handoff_text and not state.fork_results:
            _pre_iteration_text = completion_content(completion).strip()
            if _pre_iteration_text:
                pre_handoff_text = _pre_iteration_text
        return [synth_call], True, pre_handoff_text

    if state.forced_work_tool:
        # ── Do-the-work backstop (empty-completion path) ──────
        # A guidance-needing model returned no tool calls on a
        # plan-self-handoff iteration where the routing hint and
        # the plan-driven hint both correctly went silent. Without
        # this backstop the turn ends with the model's prose and
        # blocks as ``no_tools`` (hallucinated success). Synthesize
        # a call to the mode's action tool so the turn does real
        # work instead of claiming it. Clear immediately so a
        # subsequent empty completion is not re-synthesized into a
        # loop (the 2026-08-15 researcher no-verified-write block).
        _work_tool = state.forced_work_tool
        if not _work_tool_accepts_empty_arguments(
            _work_tool,
            operation_catalog=operation_catalog,
            tool_catalog=tool_catalog,
        ):
            state.unfillable_work_tool = _work_tool
            state.forced_work_tool = ""
            return [], False, pre_handoff_text
        log.warning(
            "model returned no tool calls with a do-the-work "
            "backstop pending (mode=%s, iteration=%d); kernel "
            "synthesizing tool=%s",
            mode_id,
            state.iteration,
            _work_tool,
        )
        _work_call = {
            "id": f"forced_work_empty_{state.iteration}",
            "type": "function",
            "function": {
                "name": _work_tool,
                "arguments": json.dumps({}),
            },
        }
        assistant_msg["tool_calls"] = [_work_call]
        state.forced_work_tool = ""
        return [_work_call], True, pre_handoff_text

    return [], False, pre_handoff_text


def _compute_post_handoff_hint(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    query: str,
    target_stage: str,
    target_mode_config: Any,
    capability_manifest: CapabilityManifest,
    preferred_model_id: str | None,
    suppress_routing_hint: bool,
    pool: MCPToolPool | None,
    log: logging.Logger,
) -> str:
    """Recompute the post-handoff routing hint (chained-handoff recomputation).

    The proactive routing hint was computed at Phase 1 against the *entry*
    mode. After a mid-turn handoff the new mode may still leave some of the
    original query's intents unsatisfied; recompute the hint against the new
    mode's ``satisfies_intents`` so the model can chain one handoff per
    remaining intent. Returns the recomputed hint ("" when suppressed or no
    gap remains).
    """
    # ── Chained-handoff hint recomputation ──
    # The proactive routing hint was computed in
    # Phase 1 against the *entry* mode. After a
    # mid-turn handoff the new mode may still leave
    # some of the original query's intents unsatisfied
    # (e.g. default → search resolves "research" but
    # "write" remains a gap → the next hint should
    # name markdown). Without recomputing, the model
    # lands in the first handoff mode, satisfies that
    # one intent, and stops — it gets no signal that
    # the ad-hoc workflow is incomplete. Recompute the
    # hint against the new mode's ``satisfies_intents``
    # so the model can chain one handoff per remaining
    # intent. The kernel remains a pure mapper: it
    # calls the same opaque-tag set algebra over
    # pack-authored vocabulary; it names no intents,
    # tool IDs, or routing prose here.
    #
    # Suppressed for fork children: a handoff inside
    # a fork child is the same re-routing loop the
    # Phase-1 suppression prevents. Fork children run
    # their target mode to completion without chaining
    # further handoffs.
    post_handoff_hint = ""
    if not suppress_routing_hint:
        # Accumulate the new mode's satisfied
        # intents into the chain memory so the
        # recomputed hint does not re-suggest
        # steps that already ran. The entry
        # mode's intents were added at init; each
        # handoff adds its target's intents here.
        #
        # The selected target is now the active step. Count its declared
        # intents immediately so the post-handoff hint does not reopen an
        # earlier gap and synthesize a competing transition before the target
        # gets its first completion.
        state.chain_satisfied.update(target_mode_config.satisfies_intents)
        # Per-step counters were already reset by
        # ``apply_routing`` above (before the
        # durable instance advancement so a
        # failure there does not leave a stale
        # counter).
        post_handoff_hint = _compute_capability_routing_hint(
            mode_id=target_stage,
            query=query,
            capability_manifest=capability_manifest,
            routing_targets=get_routing_targets(target_stage),
            mode_config=target_mode_config,
            extra_satisfied=state.chain_satisfied,
            planner_model_id=str(preferred_model_id or ""),
        )
        # ── Declared next-step hint (from derived view) ──
        # The handoff is recorded on the TurnResult
        # (``handoff_to``) and written to the thread;
        # the WorkflowView derives progress from
        # receipts in later thread entries. Here we
        # read the mid-turn plan when this handoff
        # lands on one of its steps, else the
        # turn-start view snapshot, to emit a
        # directive hint naming the next step's mode
        # from the declared sequence, so the model
        # knows where to go next. No mutable
        # position is advanced — the view is
        # read-only and re-derived next turn.
        _plan_next = _plan_driven_next_step(state=state, hooks=hooks, target_stage=target_stage)
        if _plan_next is not None:
            _position, _next_step = _plan_next
            # Emit the plan-driven hint via
            # the shared self-handoff guard.
            # When the next step's mode is
            # the one the turn just handed
            # off to, the guard returns ""
            # (a self-handoff hint causes
            # the forced-action enforcer to
            # synthesize a no-op
            # transition_stage to the
            # current mode, looping until
            # the iteration cap — the
            # 2026-08-11 executor→executor
            # stuck loop).
            post_handoff_hint = emit_transition_hint(
                target_mode_id=_next_step.mode_id,
                current_mode_id=target_stage,
                prose_template=(
                    "## Routing Hint\n\n"
                    "This is the next step "
                    "in the planned "
                    "workflow. Call "
                    "`transition_stage` "
                    "with target_stage_id "
                    "`{target}`."
                ),
            )
            if post_handoff_hint:
                log.info(
                    "plan-driven next step: position=%s step=%s target=%s",
                    _position.position_id,
                    _next_step.step_id,
                    _next_step.mode_id,
                )
            # ── Do-the-work backstop ──
            # The routing hint and the
            # plan-driven hint both
            # correctly go silent here,
            # leaving a guidance-needing
            # model with no directive.
            # When the effective model
            # declared ``needs_guidance``
            # and this mode has action
            # tools, arm a do-the-work
            # backstop: the empty-
            # completion enforcer will
            # synthesize a call to one
            # of the mode's action tools
            # instead of accepting prose
            # and ending blocked as
            # ``no_tools`` (the
            # 2026-08-15 researcher
            # no-verified-write block).
            # Cleared as soon as any
            # tool dispatches, so it
            # cannot loop.
            elif getattr(
                state.effective_model,
                "needs_guidance",
                False,
            ):
                _work_tools = (
                    mode_completion_effects(
                        target_stage,
                        mcp_pool=pool,
                    )
                    if pool is not None
                    else state.action_tool_ids
                )
                if _work_tools:
                    state.forced_work_tool = next(iter(sorted(_work_tools)))
                    log.info(
                        "self-handoff do-the-work backstop armed (mode=%s tool=%s)",
                        target_stage,
                        state.forced_work_tool,
                    )
    return post_handoff_hint


async def _refresh_post_handoff_forced_action(
    *,
    hooks: TurnHooks,
    state: _TurnState,
    query: str,
    target_stage: str,
    target_mode_config: Any,
    post_handoff_hint: str,
    routing_hint: str,
    log: logging.Logger,
) -> None:
    """Refresh ``state.forced_action`` for a handoff and emit the routing row.

    Both concerns are post-handoff: the enforcer re-arms against the new
    mode's routing decision (the fork list wins when both shapes are
    present), and the ``routing.decision`` ledger row records the hint the
    model will see next plus the armed decision behind it.

    When the surviving hint is empty, still emits a row with the "none"
    classification — the ledger must distinguish "all gaps closed" (this
    case) from "a hint was computed but withheld" (the ``suppressed`` flag)
    and from "no computation ran at all" (no row).
    """
    _ph_fork_targets = _compute_fork_targets(
        query=query,
        routing_targets=get_routing_targets(target_stage),
        mode_config=target_mode_config,
        extra_satisfied=state.chain_satisfied,
    )
    _post_handoff_target = _extract_hint_target(post_handoff_hint)
    _ph_transition_target = (
        _post_handoff_target
        if _post_handoff_target and not _post_handoff_target.startswith("fork")
        else ""
    )
    _ph_targets = _ph_fork_targets or ([_ph_transition_target] if _ph_transition_target else [])
    from kernel.turn_phases._turn_state import ForcedAction

    state.forced_action = ForcedAction(targets=list(_ph_targets)) if _ph_targets else None
    await _publish_routing_decision(
        hooks=hooks,
        state=state,
        mode_id=target_stage,
        query=query,
        hint_text=routing_hint or "",
        suppressed=bool(post_handoff_hint) and not routing_hint,
        forced_kind=state.forced_action.kind if state.forced_action else "",
        forced_targets=list(state.forced_action.targets) if state.forced_action else [],
        forced_exempt=_model_forced_exempt(state),
        log=log,
    )


async def _apply_post_handoff_hint_guards(
    *,
    hooks: TurnHooks,
    state: _TurnState,
    target_stage: str,
    target_mode_config: Any,
    yield_policy_override: YieldPolicy | None,
    hint_override_limit: int,
    post_handoff_hint: str,
    routing_hint: str,
    chain_advance_guidance: str,
    pending_yield: YieldAction | None,
    query: str,
    sys_segments: SystemPromptSegments,
    messages: list[dict[str, Any]],
    log: logging.Logger,
) -> tuple[str, str, YieldAction | None]:
    """Apply the suppression guards to a recomputed post-handoff hint.

    Runs the hint-override suppression (with pending-yield halt), duplicate-
    hint dedup, and the 2-cycle guard; when the hint survives, injects it as
    the routing-hint segment, builds the chain-advance guidance, and
    refreshes the forced action for the new mode. Returns
    ``(routing_hint, chain_advance_guidance, pending_yield)``.
    """

    if post_handoff_hint:
        # ── Hint-override suppression ──────
        # After the model overrides the hint
        # ``hint_override_limit`` times, stop
        # injecting further hints — the model
        # has its own routing judgment and the
        # hint is noise (the 2026-07-30 bounce:
        # model overrode ``discuss``→``ponder``
        # twice). The hint stays suppressed for
        # the rest of the turn.
        #
        # 2026-08-05: suppression alone was not
        # enough — with ``hint_override_limit=50``
        # the model kept cycling for 16
        # round-trips at ~48k prompt tokens
        # after suppression, burning 62% of the
        # session's tokens in markdown mode. Now
        # that the limit is bounded (5), also
        # arm a pending yield when the mode
        # allows it so the next iteration halts
        # with a redirect question instead of
        # burning to the 300-iteration ceiling.
        if state.hint_override_count >= hint_override_limit:
            log.warning(
                "suppressing post-handoff hint: model overrode %d hints this turn (mode=%s)",
                state.hint_override_count,
                target_stage,
            )
            post_handoff_hint = ""
            routing_hint = ""
            chain_advance_guidance = ""
            # Arm a halt: the model has
            # demonstrated it will not follow
            # routing hints this turn. Yield on
            # the next iteration (when the mode
            # allows it) so the user can
            # redirect, instead of burning the
            # remaining iteration budget.
            if pending_yield is None:
                _halt_yp = _resolve_yield_policy(target_mode_config, yield_policy_override)
                if _halt_yp.allowed or _halt_yp.fallback_mode:
                    pending_yield = YieldAction(
                        question=_halt_yp.default_question
                        or (
                            "I've overridden the suggested routing "
                            f"{state.hint_override_count} times and "
                            "am not converging. How would you like "
                            "me to proceed?"
                        ),
                        context=(
                            f"hint override limit reached "
                            f"({state.hint_override_count} "
                            f"overrides, mode={target_stage})"
                        ),
                        target_mode_id=_halt_yp.fallback_mode or "",
                    )
        elif post_handoff_hint == state.last_hint_text:
            # Duplicate-hint dedup: when the
            # recomputed hint is byte-identical
            # to the previous one, the accumulator
            # failed to advance and the model is
            # in a routing loop. Suppress
            # injection after
            # ``duplicate_hint_limit`` repeats
            # so the max-hops guard can take over
            # instead of re-injecting the same
            # prose forever.
            state.duplicate_hint_count += 1
        else:
            state.duplicate_hint_count = 0
        state.last_hint_text = post_handoff_hint
        # ── Hint-cycle guard ────────────────
        # A 2-cycle (A→B then B→A) produces two
        # *different* hint strings, so the
        # byte-identical dedup above never fires.
        # The chain_satisfied accumulator is the
        # primary breaker, but it depends on
        # accurate pack-authored
        # ``satisfies_intents``. When a stale
        # catalog drops those declarations, the
        # gap never shrinks and the hint
        # oscillates A↔B until the hard
        # ``handoff_count`` cap (wasting model
        # round-trips). Extract the target from
        # the hint and detect a repeat of a
        # target seen 2 handoffs ago — that is
        # the A→B→A signature. Suppress the hint
        # so the ``handoff_count`` backstop
        # completes the turn immediately.
        _hint_target = _extract_hint_target(post_handoff_hint)
        _cycle_detected = False
        if _hint_target:
            state.hint_target_history.append(_hint_target)
            # A 2-cycle: the latest target
            # matches the one before the
            # previous (A, B, A).
            if (
                len(state.hint_target_history) >= _kernel_settings.hint_cycle_min_len
                and state.hint_target_history[-1] == state.hint_target_history[-3]
            ):
                _cycle_detected = True
        if _cycle_detected:
            log.warning(
                "suppressing routing hint 2-cycle (mode=%s, history=%s)",
                target_stage,
                state.hint_target_history[-3:],
            )
            post_handoff_hint = ""
            routing_hint = ""
            chain_advance_guidance = ""
        elif state.duplicate_hint_count >= (_kernel_settings.duplicate_hint_limit):
            log.warning(
                "suppressing duplicate routing hint (mode=%s, repeats=%d)",
                target_stage,
                state.duplicate_hint_count,
            )
            post_handoff_hint = ""
            routing_hint = ""
            chain_advance_guidance = ""
        else:
            log.debug(
                "post-handoff routing hint mode=%s hint_len=%d hint=%s",
                target_stage,
                len(post_handoff_hint),
                post_handoff_hint[:200],
            )
            # The lifecycle briefing is already a
            # keyed segment (``N_LIFECYCLE_BRIEFING``),
            # so it is replaced by the next iteration's
            # briefing automatically — no marker
            # splitting needed here. Just append the
            # post-handoff hint as a fresh dynamic
            # segment named after the new mode's
            # residual chain direction.
            sys_segments.set_dynamic(N_ROUTING_HINT, post_handoff_hint)
            messages[0]["content"] = sys_segments.flatten()
            routing_hint = post_handoff_hint
            # Phase 7 (one control channel):
            # the chain-advance directive rides
            # the per-iteration lifecycle
            # briefing until the chain
            # completes — replacing the old
            # synthesized ``user``-message
            # escalation. Cleared when the
            # chain completes or the hint is
            # suppressed.
            chain_advance_guidance = (
                "WORKFLOW CHAIN IN FLIGHT: "
                "You are now in the `" + target_stage + "` mode — one step of a "
                "multi-step workflow. Complete "
                "this mode's work, then you "
                "MUST call `transition_stage` "
                "to continue to the next step. "
                "Do NOT end the turn without "
                "calling `transition_stage`. " + post_handoff_hint
            )
            # Refresh the forced action for the
            # new mode so the enforcer tracks
            # the post-handoff routing decision
            # (Phase 5: one enforcer; the fork
            # list wins when both shapes are
            # present).
            await _refresh_post_handoff_forced_action(
                hooks=hooks,
                state=state,
                query=query,
                target_stage=target_stage,
                target_mode_config=target_mode_config,
                post_handoff_hint=post_handoff_hint,
                routing_hint=routing_hint,
                log=log,
            )
    else:
        # The new mode satisfies all remaining
        # intents; clear the stale hint so the
        # guards don't fire on the old one.
        routing_hint = ""
        chain_advance_guidance = ""
        state.duplicate_hint_count = 0
        state.last_hint_text = ""
        # No remaining gap → no forced action.
        state.forced_action = None
        await _publish_routing_decision(
            hooks=hooks,
            state=state,
            mode_id=target_stage,
            query=query,
            hint_text="",
            suppressed=False,
            forced_kind="",
            forced_targets=[],
            forced_exempt=_model_forced_exempt(state),
            log=log,
        )
    return routing_hint, chain_advance_guidance, pending_yield


async def _intercept_yield_tool_call(
    *,
    state: _TurnState,
    mode_id: str,
    mode_config: Any,
    yield_policy_override: YieldPolicy | None,
    tool_name: str,
    tool_arguments: Any,
    tool_call_id: str,
    messages: list[dict[str, Any]],
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    log: logging.Logger,
) -> tuple[YieldAction, str] | None:
    """Handle the model's ``yield`` tool call — a first-class terminal action.

    Handled in-loop, not through the operation/tool/MCP dispatch branches
    (same pattern as ``transition_stage``). Extracts the question/context/
    target, appends a tool result so the message history stays well-formed,
    and emits the ``tool_dispatch_complete`` stage. Returns
    ``(pending_yield, question)`` for the caller to stamp ``_yielded`` and
    break the loop, or ``None`` when the tool is not ``yield``.
    """
    # ── Unified turn lifecycle: yield interception ─────────────
    # The model called ``yield`` — a first-class terminal action.
    # The kernel extracts the question/context/target, sets
    # ``_pending_yield`` and ``_yielded``, appends a tool result
    # so the message history stays well-formed, and breaks the
    # loop. The thread entry records
    # ``yielded=True`` on the thread entry with the question.
    if tool_name != _YIELD_TOOL_NAME:
        return None
    _yield_question = str(tool_arguments.get("question") or "").strip()
    _yield_context = str(tool_arguments.get("context") or "").strip()
    _yield_target = str(tool_arguments.get("target_mode_id") or "").strip()
    if not _yield_question:
        # The model called yield with no question — degenerate.
        # Use the policy's default question rather than hanging.
        _yp = _resolve_yield_policy(mode_config, yield_policy_override)
        _yield_question = _yp.default_question or (
            "I need more information to proceed. What would you like me to focus on?"
        )
    _pending_yield = YieldAction(
        question=_yield_question,
        context=_yield_context or "model-emitted yield",
        target_mode_id=_yield_target,
    )
    log.debug(
        "turn lifecycle: model emitted yield (mode=%s, iteration=%d, target=%s)",
        mode_id,
        state.iteration,
        _yield_target or "(in-place)",
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": f"Yielded to user: {_yield_question}",
        }
    )
    await emit_stage(
        "tool_dispatch_complete",
        {
            "tool": tool_name,
            "tool_kind": "yield",
            "_state.iteration": state.iteration,
            "mode_id": mode_id,
        },
    )
    return _pending_yield, _yield_question


def _arm_write_contract_backstop(
    *,
    state: _TurnState,
    mode_id: str,
    mode_config: Any,
    budget_forces_final: Callable[[], bool],
    log: logging.Logger,
) -> bool:
    """Arm the write-contract empty-completion backstop when its gate passes.

    A chat/action mode with a side-effecting completion contract
    (``action_tool_ids`` non-empty) that ends with ZERO tool calls and no
    write receipt returned prose instead of doing its work. The post-loop
    ``_parent_no_tools`` check blocks it as hallucinated success — and the
    chat-mode softening cannot rescue it because every softening branch is
    gated on ``_did_work`` (the 2026-08-14 proceed-loop guard, intentionally
    strict on zero-tool turns). Without this backstop the turn throws away
    the model's prose and the user sees a generic "no verified write" block
    instead of the answer they asked for.

    Reuses the existing ``forced_work_tool`` synthesizer: arms it with the
    mode's first action tool (sorted) so the next iteration synthesizes a
    real dispatch. The synthesizer at the top of the empty-completion block
    consumes it and clears it (one-shot); the dispatch path clears it on
    any real call, so it cannot loop. Returns True when armed (the caller
    ``continue``s so the model's prose is replaced with the tool's result,
    after which the chat-mode softening can accept the follow-up response).

    Gated narrowly to avoid masking genuine hallucination: mode resolved,
    write contract declared, no write/read receipt, zero tool calls, no
    pending forced yield (checked above; a forced yield takes precedence),
    ``forced_work_tool`` empty (not already armed — re-arming would loop),
    and budget not exhausted (no point arming a synth the cap will override
    next iteration).
    """
    _has_write_receipt = any(
        r.capability_id in state.action_tool_ids
        or bare_tool_name(r.capability_id) in state.action_tool_ids
        for r in state.effect_receipts
        if r.effect in ("write", "external_write")
    )
    _has_read_receipt = any(r.effect in ("read", "execute") for r in state.effect_receipts)
    if (
        mode_config is not None
        and state.action_tool_ids
        and not _has_write_receipt
        and not _has_read_receipt
        and state.total_tool_calls == 0
        and not state.forced_work_tool
        and not state.write_backstop_reminded
        and not budget_forces_final()
    ):
        _work_target = next(iter(sorted(state.action_tool_ids)))
        state.forced_work_tool = _work_target
        log.info(
            "write-contract backstop armed (mode=%s "
            "iteration=%d tool=%s); model returned prose with "
            "zero tool calls — synthesizing an action-tool "
            "dispatch instead of accepting a hallucinated "
            "success",
            mode_id,
            state.iteration,
            _work_target,
        )
        return True
    return False


def _arm_stalled_write_rescue(
    *,
    state: _TurnState,
    mode_id: str,
    mode_config: Any,
    content: str,
    turns_in_stage: int,
    log: logging.Logger,
) -> str:
    """Arm the one-shot stalled-write rescue when its trigger fires.

    A write-contract mode did read-only work this turn but ended with prose
    that either explicitly ANNOUNCES a write that never happened (the
    2026-09-02 write-announcement loop), or stalled in a read loop across
    multiple iterations without committing to a write (the 2026-09-04
    read-loop burn). The empty-completion backstop cannot fire (it requires
    ``total_tool_calls == 0``) and the chat-mode softening downstream accepts
    the turn. The rescue is a one-shot Phase-7 guidance line (rides the next
    iteration's lifecycle briefing): it names the mode's action tool and
    directs immediate action. No kernel-synthesized dispatch here — an
    MCP-native action tool requires parameters the kernel cannot fabricate.

    Trigger is structured: mode declares action tools and has 0 write
    receipts; read receipts are present (real non-write work was done);
    0 writes were attempted; and either prose announced a write
    (``_STALLED_WRITE_PATTERNS``) OR the mode has stalled in stage >=
    ``stage_nudge_threshold`` without producing dense content. Returns the
    guidance line when fired ("" otherwise); the caller ``continue``s and
    the briefing carries it for exactly one iteration.
    """
    _has_write_receipt = any(
        r.capability_id in state.action_tool_ids
        or bare_tool_name(r.capability_id) in state.action_tool_ids
        for r in state.effect_receipts
        if r.effect in ("write", "external_write")
    )
    _has_read_receipt = any(r.effect in ("read", "execute") for r in state.effect_receipts)
    _has_write_attempt = any(
        bare_tool_name(n) in state.action_tool_ids or n in state.action_tool_ids
        for n in state.called_tool_names
    )
    _announcement_match = bool(_STALLED_WRITE_PATTERNS.search(content)) if content else False
    _is_chat = mode_config.mode_kind == "chat" if mode_config else False
    _has_dense = len(content.strip()) >= _kernel_settings.chat_mode_dense_content_min_chars
    _stalled_at_threshold = turns_in_stage >= _kernel_settings.stage_nudge_threshold and not (
        _is_chat and _has_dense
    )

    if (
        mode_config is not None
        and state.action_tool_ids
        and not _has_write_receipt
        and _has_read_receipt
        and not _has_write_attempt
        and not state.stalled_write_rescue_fired
        and (_announcement_match or _stalled_at_threshold)
    ):
        state.stalled_write_rescue_fired = True
        _rescue_action_list = ", ".join(sorted(state.action_tool_ids))
        if _announcement_match:
            _stalled_write_guidance = (
                "STOP ANNOUNCING AND DISPATCH. Your previous "
                "response described a write that never happened — "
                "no write tool was called this turn. You have all "
                "the information you need. Call one of "
                f"[{_rescue_action_list}] NOW with complete "
                "arguments in this iteration. Do NOT narrate the "
                "write before making the tool call; narration "
                "instead of the tool call wastes the user's time."
            )
        else:
            _stalled_write_guidance = (
                "COMMIT TO A WRITE OR CONCLUDE. You have gathered "
                "evidence across read calls but have not called any "
                f"action tool. Call one of [{_rescue_action_list}] "
                "NOW with complete arguments in this iteration to land "
                "your work, or synthesize your final findings."
            )
        log.warning(
            "stalled-write rescue armed (mode=%s iteration=%d "
            "tools=%s announcement=%s): read-only work with zero "
            "write attempts — one-shot dispatch directive injected "
            "into the next iteration's briefing",
            mode_id,
            state.iteration,
            sorted(state.action_tool_ids),
            _announcement_match,
        )
        return _stalled_write_guidance
    return ""


async def _begin_recovery_record(
    *,
    hooks: TurnHooks,
    mode_id: str,
    tool_name: str,
    tool_kind: str,
    tool_arguments: Any,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    pool: MCPToolPool | None,
    log: logging.Logger,
) -> tuple[str, str]:
    """Begin a recovery record for one dispatchable tool call.

    Resolves the tool's effect (read/execute/write) for the retry policy,
    stamps the active ``WorkflowPosition``'s current step id for durable
    position correlation, and calls ``recovery_service.begin``. Best-effort:
    a failure is logged and swallowed. Returns
    ``(recovery_item_id, recovery_retry_policy)``.

    An empty ``recovery_item_id`` means no durable record exists. The caller
    must not dispatch effectful work in that case: the retry policy is
    resolved before ``begin`` is attempted, so it is still accurate when the
    begin fails, and it is what tells the caller whether the call had side
    effects. Read-only (``safe``) work may proceed without a record.
    """
    assert hooks.services.recovery_service is not None  # guarded by the caller
    recovery_item_id = ""
    recovery_retry_policy = "safe"
    try:
        effect = "read"
        if tool_name in operation_catalog:
            effect = str(getattr(operation_catalog[tool_name], "effect", "read") or "read")
        elif tool_name in tool_catalog:
            effect = str(getattr(tool_catalog[tool_name], "effect", "read") or "read")
        elif tool_kind == "mcp_tool":
            # The pool spec's read_only_hint is the server-declared proof the
            # tool has no side effects; without it the record stays execute
            # (fail closed). Reads retry safely; effectful work needs confirm.
            effect = "execute"
            spec_fn = getattr(pool, "tool_spec", None) if pool is not None else None
            if spec_fn is not None:
                spec = spec_fn(tool_name)
                if spec is not None and bool(getattr(spec, "read_only_hint", False)):
                    effect = "read"
        recovery_retry_policy = "safe" if effect == "read" else "confirm"
        # ── Durable workflow-position correlation ──────────
        # When a ``WorkflowPosition`` is active, stamp the
        # recovery record with the current step id so stall
        # prompts and operator detail views can attribute the
        # stalled work to its workflow step.
        _wi_step_id = ""
        if hooks.workflow.workflow_position is not None:
            try:
                _position_for_record = hooks.workflow.workflow_position()
            except Exception:  # pylint: disable=broad-except
                _position_for_record = None
            if _position_for_record is not None:
                _wi_step_id = getattr(_position_for_record, "current_step_id", "") or ""
        started_record = await hooks.services.recovery_service.begin(
            RecoveryRecord(
                identity=_build_recovery_identity(hooks),
                mode_id=mode_id,
                stage_id=_current_recovery_stage_id(
                    hooks=hooks,
                ),
                step_id=_wi_step_id,
                target_kind=cast(Any, tool_kind),
                target_id=tool_name,
                effect=cast(Any, effect),
                parameters=(tool_arguments if isinstance(tool_arguments, dict) else {}),
                retry_policy=cast(Any, recovery_retry_policy),
                owner_pid=os.getpid(),
            )
        )
        recovery_item_id = started_record.work_item_id
    except Exception as recovery_exc:  # pylint: disable=broad-except
        log.warning("recovery begin failed for %s: %s", tool_name, recovery_exc)
    return recovery_item_id, recovery_retry_policy


async def _begin_tool_dispatch(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    max_tool_iterations: int,
    tool_name: str,
    tool_arguments: Any,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    pool: MCPToolPool | None,
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    log: logging.Logger,
) -> tuple[str, float, str, str]:
    """Emit the ``tool_dispatch`` stage and begin the recovery record.

    Determines the tool kind for stage telemetry (``"transition"`` is
    special-cased so the transport can distinguish a workflow/routing/fork
    action from a plain tool call), renders the operator-visible display
    label, emits ``tool_dispatch``, stamps the dispatch start time, and
    begins a recovery record (skipped for first-class terminal/routing
    actions — their target kinds are not part of ``RecoveryTargetKind``).
    Returns ``(tool_kind, dispatch_started, recovery_item_id,
    recovery_retry_policy)``.
    """
    if tool_name == _TRANSITION_TOOL_NAME:
        _tool_kind = "transition"
    elif tool_name == _YIELD_TOOL_NAME:
        _tool_kind = "yield"
    elif tool_name in operation_catalog:
        _tool_kind = "operation"
    elif tool_name in tool_catalog:
        _tool_kind = "pack_tool"
    else:
        _tool_kind = "mcp_tool"
    # Operator-visible display label: render the tool's
    # ``display_template`` against the call params (display-only;
    # never enters model context). Empty when the tool has no
    # template — hosts fall back to their own arg preview.
    _display_label = ""
    _tool_streams_output = False
    if isinstance(tool_arguments, dict):
        _tool_definition = tool_catalog.get(tool_name)
        _display_template = getattr(_tool_definition, "display_template", "") or ""
        if _display_template:
            _display_label = _resolve_tool_display_label(
                _display_template,
                tool_arguments,
            )
        # Streamed-output posture: transports open a live output
        # region only for tools whose ``.tool.yml`` declares
        # ``stream_output`` — the flag travels on the dispatch event
        # so the region is armed before the first line arrives.
        _tool_streams_output = bool(getattr(_tool_definition, "stream_output", False))
    await emit_stage(
        "tool_dispatch",
        {
            "tool": tool_name,
            "tool_kind": _tool_kind,
            "arguments": tool_arguments if isinstance(tool_arguments, dict) else {},
            "display": _display_label,
            "stream_output": _tool_streams_output,
            "_state.iteration": state.iteration,
            "tool_calls_so_far": state.total_tool_calls + 1,
            "max_tool_calls": max_tool_iterations,
            "mode_id": mode_id,
        },
    )
    _tool_dispatch_started = time.monotonic()
    recovery_item_id = ""
    recovery_retry_policy = "safe"
    # Skip recovery records for first-class terminal/routing actions
    # (``transition`` and ``yield``). Their target kinds are not part
    # of ``RecoveryTargetKind`` (recovery.py), so constructing a
    # ``RecoveryRecord`` for them raises a pydantic ``literal_error``
    # and only logs a misleading "recovery begin failed" warning.
    # The effect resolution, position correlation, and begin call live
    # in ``_begin_recovery_record`` (best-effort).
    if hooks.services.recovery_service is not None and _tool_kind not in (
        "transition",
        "yield",
    ):
        recovery_item_id, recovery_retry_policy = await _begin_recovery_record(
            hooks=hooks,
            mode_id=mode_id,
            tool_name=tool_name,
            tool_kind=_tool_kind,
            tool_arguments=tool_arguments,
            operation_catalog=operation_catalog,
            tool_catalog=tool_catalog,
            pool=pool,
            log=log,
        )
    return _tool_kind, _tool_dispatch_started, recovery_item_id, recovery_retry_policy


def _advance_turn_plan_position(*, state: _TurnState, target_stage: str) -> None:
    """Point the turn's mid-turn plan at the step a handoff lands on.

    Moves ``current_step_id`` forward to the first declared step at or after
    the current one whose mode is ``target_stage``. An off-plan handoff
    leaves the position untouched so ``_on_plan_turn_position`` reports it
    off-plan and callers fall back to intent-gap routing.
    """
    position = getattr(state, "turn_plan_position", None)
    if position is None:
        return
    steps = tuple(position.declared_steps)
    current = position.step_by_id(position.current_step_id)
    start = steps.index(current) if current is not None else 0
    for step in steps[start:]:
        if step.mode_id == target_stage:
            if step.step_id != position.current_step_id:
                state.turn_plan_position = position.model_copy(
                    update={"current_step_id": step.step_id}
                )
            return


def _on_plan_turn_position(*, state: _TurnState, target_stage: str) -> Any:
    """Return the turn's mid-turn plan when ``target_stage`` is its current step."""
    position = getattr(state, "turn_plan_position", None)
    if position is None:
        return None
    current = position.step_by_id(position.current_step_id)
    if current is None or current.mode_id != target_stage:
        return None
    return position


def _plan_driven_next_step(*, state: _TurnState, hooks: TurnHooks, target_stage: str) -> Any:
    """Return ``(position, next_step)`` for the plan-driven post-handoff hint.

    A mid-turn plan the handoff landed on names the declared step after the
    current one; on its last step it names the current step, which the
    self-handoff guard turns into silence. Otherwise the turn-start view's
    current step is the next step. ``None`` when no plan applies.

    The turn-start-view branch is front-aware: it only names a next step
    when the handed-off-to mode IS the view's current step mode — the handoff
    landed on the step the plan says is current. When the handoff lands on a
    mode the plan does not consider current (e.g. an off-plan
    ``coding_review`` while the pointer is parked on an abandoned earlier
    step, or the pointer is empty because every open step precedes the
    completion frontier), there is no in-plan "next" to name — returning it
    would route backward and the enforcer would force that transition over
    the model's refusal (the 2026-10-30 t1107/t1108 loop). ``None`` keeps
    the hint silent and the turn in the mode the model chose.
    """
    planned = _on_plan_turn_position(state=state, target_stage=target_stage)
    if planned is not None:
        steps = tuple(planned.declared_steps)
        current = planned.step_by_id(planned.current_step_id)
        following = steps[steps.index(current) + 1 :]
        return planned, (following[0] if following else current)
    if hooks.workflow.workflow_position is None:
        return None
    try:
        position = hooks.workflow.workflow_position()
    except Exception:  # pylint: disable=broad-except
        return None
    if position is None or not position.current_step_id:
        return None
    step = position.step_by_id(position.current_step_id)
    if step is None or step.mode_id != target_stage:
        # The handoff is off the plan's current step — no in-plan next
        # step applies. Naming one would be a backward or sideways route.
        return None
    return position, step


def _remaining_chain_steps(
    *,
    state: _TurnState,
    query: str,
    target_stage: str,
    target_mode_config: Any,
) -> list[str]:
    """Compute the routing targets that still cover a gap intent after the handoff.

    When the handoff lands on a step of a plan declared this turn, the plan
    is authoritative: the remaining steps are the declared steps after it.
    Otherwise tag-blind: manipulates opaque intent-tag sets and routing
    target ids; it names no intents. Excludes the handoff target itself.
    """
    planned = _on_plan_turn_position(state=state, target_stage=target_stage)
    if planned is not None:
        steps = tuple(planned.declared_steps)
        current = planned.step_by_id(planned.current_step_id)
        return [step.mode_id for step in steps[steps.index(current) + 1 :]]
    post_handoff_satisfied = set(state.chain_satisfied) | set(target_mode_config.satisfies_intents)
    remaining_gap = (
        _detect_query_intents(
            query=query,
            routing_targets=get_routing_targets(target_stage),
        )
        - post_handoff_satisfied
    )
    remaining_steps: list[str] = []
    if remaining_gap:
        for rid in get_routing_targets(target_stage):
            rmode = get_workflow_catalog().get(rid)
            if rmode is None or rid == target_stage:
                continue
            if set(rmode.routing_intent_tags) & remaining_gap and rid not in remaining_steps:
                remaining_steps.append(rid)
    return remaining_steps


def _refresh_user_message_capability_block(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    query: str,
    target_stage: str,
    capability_manifest: CapabilityManifest,
    messages: list[dict[str, Any]],
    log: logging.Logger,
) -> None:
    """Reassemble this turn's own user message with the post-handoff manifest.

    The loop rule stands — the kernel never synthesizes new ``user``
    messages — but the turn's own user message is the newest user state,
    and after a mid-turn handoff its capability block still described the
    entry mode (it was assembled at turn start before the tool surface was
    rebuilt). When the host renders that block as authoritative, it
    contradicts the recompiled function schema and the model may obey the
    stale text instead of the live tools (the 2026-10-10 turn-664
    incident: the executor read "mode: default / 16 tools" post-handoff
    and reported the coding tools as unavailable instead of implementing).

    Replaces the message the turn already authored in place
    (``state.transcript_start`` names it). Failures are logged and
    swallowed — the handoff proceeds; the entry-mode block stays.
    """
    assemble_user = hooks.context.assemble_user_context
    if assemble_user is None:
        return
    try:
        refreshed_context = assemble_user(target_stage, query, "", capability_manifest)
        prior_content = str(messages[state.transcript_start].get("content") or "")
        _marker = "\n\n## User Query\n\n"
        _head = prior_content[: prior_content.find(_marker)] if _marker in prior_content else ""
        _briefing = ""
        _briefing_marker = "## Pre-turn Briefing\n\n"
        if _briefing_marker in _head:
            _briefing = _head.split(_briefing_marker, 1)[1].split("\n\n", 1)[0]
        refreshed_parts: list[str] = []
        if _briefing:
            refreshed_parts.append(f"## Pre-turn Briefing\n\n{_briefing}")
        if refreshed_context:
            refreshed_parts.append(refreshed_context)
        refreshed_parts.append(f"## User Query\n\n{query}")
        refreshed_content = "\n\n".join(refreshed_parts)
        messages[state.transcript_start]["content"] = refreshed_content
        if state.messages is not None:
            state.messages[state.transcript_start]["content"] = refreshed_content
    except Exception as refresh_exc:  # pylint: disable=broad-except
        log.warning(
            "user-message capability refresh failed after handoff to '%s': %s "
            "(the entry-mode block stays)",
            target_stage,
            refresh_exc,
        )


def _recompile_manifest_and_refresh_user(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    query: str,
    tool_schemas: list[dict[str, Any]],
    target_stage: str,
    target_mode_config: Any,
    messages: list[dict[str, Any]],
    log: logging.Logger,
) -> CapabilityManifest:
    """Recompile the capability manifest and refresh the user block on handoff."""
    manifest = compile_capability_manifest(tool_schemas, mode_config=target_mode_config)
    _refresh_user_message_capability_block(
        state=state,
        hooks=hooks,
        query=query,
        target_stage=target_stage,
        capability_manifest=manifest,
        messages=messages,
        log=log,
    )
    return manifest


def _build_structured_handoff_context(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    target_stage: str,
    target_mode_config: Any,
    delegated_goal: str,
    context_payload: str,
    sys_segments: SystemPromptSegments,
    messages: list[dict[str, Any]],
    log: logging.Logger,
) -> None:
    """Build and inject the structured handoff context for the receiving mode.

    Gives the receiving mode awareness of its position in the chain so it
    knows it is not the final step and should hand off when done.
    ``from_mode`` is the source mode_id; ``chain_position`` is the 1-based
    position of this handoff target in the turn's chain; ``remaining_steps``
    are the routing targets whose intent tags still cover a gap intent after
    this handoff (i.e. the steps still to run). Tag-blind: the kernel only
    manipulates opaque intent-tag sets and routing target ids; it names no
    intents. Failures are logged and swallowed — the handoff proceeds.
    """
    # ── Structured handoff context ───────────────
    try:
        remaining_steps = _remaining_chain_steps(
            state=state,
            query=query,
            target_stage=target_stage,
            target_mode_config=target_mode_config,
        )
        chain_position = len(state.chain_satisfied) + 1

        dg = delegated_goal
        cp = context_payload

        # Inject the active plan's rendered block
        # so the receiving mode knows the plan it
        # is executing — not just its mode id and
        # chain position. Without this the executor
        # sees a bare ``step_query`` and has no
        # visibility into the plan that was
        # presented (the 2026-08-09 plan-amnesia
        # incident).
        _handoff_plan_text = ""
        try:
            _handoff_pos = (
                hooks.workflow.workflow_position() if hooks.workflow.workflow_position else None
            )
        except Exception:
            _handoff_pos = None
        if _handoff_pos is not None:
            _handoff_plan_text = (getattr(_handoff_pos, "plan_text", "") or "").strip()

        # Terminal-step directive: when there are no
        # remaining steps, tell the model to COMPLETE
        # and respond when its work is done. The
        # previous unconditional "hand off to the next step"
        # line contradicted the "(none — this is the
        # final step)" sentinel and left the terminal
        # mode (e.g. markdown) flailing with no
        # completion signal (2026-07-30 incident).
        # Do NOT forbid mid-turn handoffs: a terminal
        # mode may still need to route to another mode
        # for a fresh read budget or state reasons
        # (2026-11-12 turn 1247: coding_execute hit the
        # 50-call read cap, tried to hand off to
        # coding_review for a fresh budget, but the
        # "do NOT call transition_stage" directive
        # made the model narrate the handoff in prose
        # instead of calling the tool).
        if remaining_steps:
            next_directive = (
                "- After you complete your work, hand off to "
                "the next step by calling "
                "`transition_stage`.\n"
            )
        else:
            next_directive = (
                "- You are the final step in this chain. "
                "When your work is complete, respond to the user "
                "directly. If you need to hand off mid-turn "
                "(e.g. for a fresh read budget or state reasons), "
                "call `transition_stage` as usual.\n"
            )
        handoff_context = (
            "\n\n## Handoff Context\n"
            f"- You were handed off from: `{mode_id}`\n"
            f"- Chain position: {chain_position} of "
            f"{chain_position + len(remaining_steps)}\n"
            f"- Remaining steps after this one: "
            f"{_format_remaining_steps(remaining_steps)}\n"
        )
        if _handoff_plan_text:
            handoff_context += f"\n## Plan You Are Executing\n{_handoff_plan_text}\n"
        if dg:
            handoff_context += f"\n## Your Current Task\n{dg}\n"
        if cp:
            handoff_context += f"\n## Provided Context\n{cp}\n"
        handoff_context += f"\n{next_directive}"
        # Route handoff context through segments
        # so the stable base stays untouched and
        # this per-turn content is replaceable.
        sys_segments.set_dynamic(N_HANDOFF_CONTEXT, handoff_context)
        messages[0]["content"] = sys_segments.flatten()
    except Exception as ctx_exc:  # pylint: disable=broad-except
        log.warning(
            "failed to build handoff context for mode=%s: %s",
            target_stage,
            ctx_exc,
        )


def _apply_handoff_entry_routing_gate(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    query: str,
    target_stage: str,
    entry_result: Any,
    routing_ctx: RoutingContext,
    promises_routing: bool,
    preferred_model_id: str | None,
    log: logging.Logger,
) -> None:
    """The handoff origin of the kernel-driven next-handoff / plan-failure contract.

    One contract, two origins: ``execute_entry_phase`` applies the same rules
    at turn start (returning an ``early_return`` TurnResult for a plan
    failure), while this gate is the mid-turn handoff origin — it cannot
    return an early result, so it stamps ``state.plan_failed`` and the turn
    loop's ``StopLoop`` guard surfaces the same recovery prompt, rendered by
    the shared ``build_plan_failure_recovery`` in ``_intercept_mode_handoff``.

    Data-driven: a non-empty ``target_stage_id`` in the entry-op result IS the
    routing contract, so the kernel drives the next handoff for any op that
    returns one — no op-id list. Work ops (``web_search``) return their own
    output shape with no routing target and are never misread as failed plans
    (the 2026-07-30 ``search`` incident). When the planner returned no
    ``target_stage_id`` and the mode declared a routing contract, mark the plan
    failed (parse failure, model error) — the turn loop surfaces the
    deterministic recovery prompt.
    """
    _planned_next = str((entry_result.output_json or {}).get("target_stage_id", "") or "").strip()
    if _planned_next:
        state.pending_planned_handoff = _planned_next
        # The plan prose lives in the
        # thread's ``response_text``; the
        # WorkflowView derives declared/
        # completed steps from it on the
        # next turn. No mutable position
        # is persisted. The coordinator
        # save goes through the shared
        # ``save_route_decision`` — the
        # same builder the turn-start
        # origin uses, so one metadata
        # shape and one failure posture
        # own the resume hint.
        save_route_decision(
            hooks,
            routing_ctx,
            target_mode_id=_planned_next,
            reason=(
                entry_result.output_json.get("rationale") or f"planned handoff from {target_stage}"
            ),
        )
        log.debug(
            "kernel-driven next handoff from planner mode=%s target=%s (planned by entry op)",
            target_stage,
            _planned_next,
        )
    elif promises_routing:
        # ── Plan failure mid-turn ──
        # The planner returned no
        # ``target_stage_id`` (parse
        # failure, model error). Do NOT
        # continue in ``plan`` mode — the
        # post-handoff hint generator
        # would re-hallucinate a target
        # and the model would improvise
        # around it (the 2026-07-30
        # bounce). Mark the model
        # unreliable for planning and
        # break the loop with a
        # deterministic recovery prompt
        # so the user re-issues or
        # names a target directly.
        #
        # Only fire for modes that
        # declared a routing contract.
        # A work action mode (e.g.
        # ``search``/``web_search``) has
        # no ``target_stage_id`` by
        # design — that is NOT a plan
        # failure, and must not hard-stop
        # the turn (2026-07-30 incident).
        _plan_fail_reason = str(
            (entry_result.output_json or {}).get("rationale", "")
            or "the planner returned no routing target"
        ).strip()
        state.plan_failed = True
        state.plan_failed_mode = target_stage
        state.plan_failed_reason = _plan_fail_reason
        from kernel.routing_vocabulary import (
            mark_plan_unreliable_for_model,
        )

        mark_plan_unreliable_for_model(str(preferred_model_id or ""))
        log.warning(
            "plan_workflow in mid-turn "
            "handoff returned no target "
            "(mode=%s, reason=%s); marking "
            "model unreliable and breaking",
            target_stage,
            _plan_fail_reason,
        )


def _handle_entry_operation_failure(
    *,
    state: _TurnState,
    query: str,
    target_stage: str,
    entry_exc: Exception,
    promises_routing: bool,
    preferred_model_id: str | None,
    log: logging.Logger,
) -> str:
    """Handle a raised entry operation: unreliable-marking and the hard-fail stamp.

    When the failed mode is a routing entry op (e.g. ``plan_workflow`` timed
    out), marks the model unreliable for that op so the routing-hint generator
    stops re-escalating to it on subsequent turns (the 2026-07-31 incident:
    ``plan_workflow`` timed out, this branch set ``entry_failed`` but did NOT
    mark the model unreliable, so the hint generator re-escalated to ``plan``
    on the next turn and timed out again identically). Marks the turn as
    hard-failed: an action mode (e.g. ``search``) whose entry operation
    produced no data has nothing for the model to work on — continuing in
    that mode lets the model drift into an unrelated action mode (e.g.
    ``coding``) and author a tangible-but-wrong artifact as the "answer" (the
    2026-07-25 ``crew/`` incident). Returns the failure tool-output text.
    """
    entry_output = f"Entry operation failed: {type(entry_exc).__name__}: {entry_exc}"
    log.warning(
        "entry operation for handoff mode=%s failed: %s",
        target_stage,
        entry_exc,
    )
    if promises_routing:
        from kernel.routing_vocabulary import (
            mark_plan_unreliable_for_model,
        )

        mark_plan_unreliable_for_model(str(preferred_model_id or ""))
        log.warning(
            "plan entry operation in mid-turn "
            "handoff raised (mode=%s, exc=%s); "
            "marking model %s unreliable for "
            "planning and breaking",
            target_stage,
            type(entry_exc).__name__,
            preferred_model_id,
        )
    state.entry_failed = True
    state.entry_failed_mode = target_stage
    state.entry_failed_reason = f"{type(entry_exc).__name__}: {entry_exc}"
    return entry_output


def _record_turn_plan_position(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    target_stage: str,
    entry_result: Any,
    origin: str,
    log: logging.Logger,
) -> None:
    """Record a produced plan on the turn state — the single plan recorder.

    Both entry origins route through this one recorder. The turn-start
    path previously staged the prefix and seeded the host position inline
    while the handoff path set ``turn_plan_position`` only — two
    implementations of one concern that drifted into the discarded-plan
    incident (56 plans produced across the recorded session, 2 shown:
    escalation into the planner only ever happens mid-turn, and that path
    never staged the prefix).

    The origin-gated rules are deliberate and documented:

    - ``handoff``: the position lands on ``state.turn_plan_position`` so the
      rest of this turn's handoffs treat it as authoritative; the prefix
      is staged only for multi-step plans — a one-line chain is just the
      handoff the model was already making, and prefixing it would add
      ceremony without information.
    - ``turn_start``: the prefix is staged whenever the entry phase
      produced one (``execute_entry_phase`` already applied the any-steps
      rule when computing ``plan_prefix``); ``turn_plan_position`` is not
      set, preserving entry-phase semantics. The staged prefix survives
      even when the compiled steps are empty, matching the entry phase's
      raw-steps staging rule.

    Both origins persist the position through the host updater when one
    is wired and none exists yet.
    """
    try:
        from kernel.workflow_position import WorkflowPosition

        if origin == "turn_start":
            if entry_result.plan_prefix:
                state.plan_prefix = entry_result.plan_prefix
            workflow_steps = list(entry_result.workflow_steps)
            if not workflow_steps:
                return
            position = WorkflowPosition(
                declared_steps=tuple(workflow_steps),
                current_step_id=workflow_steps[0].step_id,
                mode_id=workflow_steps[0].mode_id,
                plan_text=entry_result.plan_prefix,
                spawned_from="plan_workflow_op",
            )
        else:
            plan_steps = _plan_steps_to_workflow_steps(
                list((entry_result.output_json or {}).get("steps") or [])
            )
            if not plan_steps:
                return
            plan_text = (entry_result.output_text or "").strip()
            position = WorkflowPosition(
                declared_steps=tuple(plan_steps),
                current_step_id=plan_steps[0].step_id,
                mode_id=target_stage,
                plan_text=plan_text,
                spawned_from="plan_workflow_op",
            )
            state.turn_plan_position = position
            if plan_text and len(plan_steps) > 1:
                state.plan_prefix = plan_text
        updater = hooks.workflow.workflow_position_updater
        if updater is None:
            return
        existing = (
            hooks.workflow.workflow_position()
            if callable(hooks.workflow.workflow_position)
            else None
        )
        if existing is None:
            updater(position)
    except Exception as position_exc:  # pylint: disable=broad-except
        log.warning("plan position persistence failed: %s", position_exc)


async def _run_handoff_entry_operations(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    query: str,
    target_stage: str,
    target_mode_config: Any,
    ctx: Any,
    ledger: CallLedger,
    execution_policy: ExecutionPolicy | None,
    routing_ctx: RoutingContext,
    preferred_model_id: str | None,
    pool: MCPToolPool,
    log: logging.Logger,
) -> str:
    """Run the handoff target mode's entry operations (with plan contracts).

    Plan resume-awareness: when the handoff target is ``plan`` while a
    broader ``plan_workflow_op`` instance is still in flight, resume that
    instance's next step instead of blindly re-running ``plan_workflow``
    against a continuation/status query. For routing-declared action
    modes, runs the entry operations and applies the kernel-driven
    next-handoff and plan-failure contracts (the shared
    ``save_route_decision`` builder, the plan-failure stamp, and
    ``state.entry_failed`` on an exception).
    Returns the entry output text (empty when the mode has no entry ops).
    """
    # Action modes (e.g. search) run entry
    # operations (e.g. web_search) that produce
    # the mode's output. Without running them the
    # model lands in search mode with no web_search
    # tool (it's an operation, not a tool) and no
    # results — it correctly says "I don't have
    # web_search." Run the entry operations and
    # inject their output as a tool result so the
    # model has the data to work with.
    entry_output = ""
    # ── Plan resume-awareness ──────────────
    # When the handoff target is ``plan`` while a
    # broader ``plan_workflow_op`` instance is
    # still in flight, resume that instance's next
    # step instead of blindly re-running
    # ``plan_workflow`` against a continuation/
    # status query. The planner has no awareness
    # of the existing plan and fails with "No
    # installed mode provides a continue/status
    # capability" (the 2026-08-01
    # plan→markdown→learn→re-plan failure). This
    # mirrors the turn-start resume path
    # (``_coordinator_routing_hint``) for the
    # mid-turn handoff case.
    _promises_routing = _promises_routing_contract(target_mode_config)
    _plan_resume_target = (
        _active_position_resume_in_flight_target(hooks) if _promises_routing else ""
    )
    if _plan_resume_target:
        # Resuming an active plan: do NOT run the
        # planner entry op (it would refuse the
        # continuation query). Drive the handoff
        # to the instance's next step directly.
        entry_output = f"Resuming the active plan; next step `{_plan_resume_target}`."
        state.pending_planned_handoff = _plan_resume_target
        log.info(
            "plan mid-turn handoff resuming active instance; target=%s (skip re-planning)",
            _plan_resume_target,
        )
    elif target_mode_config.mode_kind == "action" and target_mode_config.entry_operation_ids:
        try:
            # When the handoff targets a step in
            # the active plan, use its derived
            # step_query instead of the original
            # user query.
            _step_query = ""
            try:
                _active_pos = (
                    hooks.workflow.workflow_position() if hooks.workflow.workflow_position else None
                )
            except Exception:
                _active_pos = None

            if _active_pos and _active_pos.current_step_id:
                _next_step = _active_pos.step_by_id(_active_pos.current_step_id)
                if _next_step and _next_step.mode_id == target_stage:
                    _step_query = _next_step.step_query

            entry_ctx = ctx.model_copy(
                update={
                    "mode_id": target_stage,
                    "query": _step_query or ctx.query,
                }
            )
            entry_result = await run_mode_entry_operations(
                target_stage,
                entry_ctx,
                ledger=ledger,
                execution_policy=execution_policy,
            )
            entry_output = entry_result.output_text.strip() or "Done"
            # ── Kernel-driven next handoff ──
            # The routing-contract application (shared coordinator
            # save / pending next handoff / plan-failure stamping)
            # lives in ``_apply_handoff_entry_routing_gate`` — the
            # handoff origin of the one contract.
            _apply_handoff_entry_routing_gate(
                state=state,
                hooks=hooks,
                query=query,
                target_stage=target_stage,
                entry_result=entry_result,
                routing_ctx=routing_ctx,
                promises_routing=_promises_routing,
                preferred_model_id=preferred_model_id,
                log=log,
            )
            if _promises_routing:
                _record_turn_plan_position(
                    state=state,
                    hooks=hooks,
                    target_stage=target_stage,
                    entry_result=entry_result,
                    origin="handoff",
                    log=log,
                )
        except Exception as entry_exc:  # pylint: disable=broad-except
            # The failure handling (unreliable-marking + hard-fail stamp)
            # lives in ``_handle_entry_operation_failure``.
            entry_output = _handle_entry_operation_failure(
                state=state,
                query=query,
                target_stage=target_stage,
                entry_exc=entry_exc,
                promises_routing=_promises_routing,
                preferred_model_id=preferred_model_id,
                log=log,
            )
    return entry_output


async def _run_mode_pre_turn_operations(
    *,
    mode_id: str,
    build_entry_ctx: Callable[..., Any],
    ledger: CallLedger,
    execution_policy: ExecutionPolicy | None,
    log: logging.Logger,
) -> OperationResult:
    """Run ``pre_turn_operation_ids`` for one mode — the single runner.

        Both entry origins route through this function: turn start calls it
    directly (its briefing feeds prompt assembly) and the mid-turn handoff
    calls it through ``_run_handoff_pre_turn_operations``. The error posture
    mirrors ``run_mode_pre_turn_operations``: an explicit abort policy propagates
    preparation failures. Otherwise an
    ``ApprovalRequired`` propagates to the turn wrapper's existing handler
    (the host must see the approval gate), while any other failure stays
    isolated — a flaky prewarm target logs a warning and the turn continues
    (the 2026-09-10 scratch-dir approval prompt is why prewarms must run at
    both origins at all).
    """
    try:
        pre_ctx = build_entry_ctx(
            mode_id=mode_id,
        )
        return await run_mode_pre_turn_operations(
            mode_id,
            pre_ctx,
            ledger=ledger,
            execution_policy=execution_policy,
        )
    except ApprovalRequired:
        raise
    except Exception as pre_exc:  # pylint: disable=broad-except
        configured_mode = get_workflow_catalog().get(mode_id)
        if configured_mode is not None and configured_mode.pre_turn_failure_policy == "abort":
            raise
        log.warning(
            "pre_turn targets failed for mode '%s': %s",
            mode_id,
            pre_exc,
        )
        return OperationResult()


async def _run_handoff_pre_turn_operations(
    *,
    mode_id: str,
    build_entry_ctx: Callable[..., Any],
    ledger: CallLedger,
    execution_policy: ExecutionPolicy | None,
    log: logging.Logger,
) -> None:
    """The handoff origin of the one pre-turn operations runner.

    Both entry origins route through ``_run_mode_pre_turn_operations``: turn
    start calls it directly (its briefing feeds prompt assembly), and the
    mid-turn handoff calls it through this thin wrapper (no briefing is
    consumed). The former wrapper duplicated the runner's error posture —
    ``ApprovalRequired`` passthrough plus a warning swallow — but that
    posture already lives once inside ``run_mode_pre_turn_operations``
    (``ipsar_fsm``), so the copy was deleted, not gated.

    Without this, lifecycle-bound prewarms (the bash pack's ``sandbox_facts``
    session probe) never run for a mode reached mid-turn, so the first
    effectful gate in that mode sees a MISSING containment fact and the host
    policy engine fail-closed to an approval prompt even though the command
    would have run sandboxed (the 2026-09-10 scratch-dir approval prompt).
    """
    await _run_mode_pre_turn_operations(
        mode_id=mode_id,
        build_entry_ctx=build_entry_ctx,
        ledger=ledger,
        execution_policy=execution_policy,
        log=log,
    )


def _advance_handoff_workflow_position(
    *,
    hooks: TurnHooks,
    departing_mode_id: str,
    target_stage: str,
    query: str,
    rationale: str,
    routing_hint: str,
    log: logging.Logger,
) -> None:
    if hooks.workflow.workflow_position is None:
        return
    try:
        from kernel.workflow_position import advance_step

        position = hooks.workflow.workflow_position()
        updater = hooks.workflow.workflow_position_updater
        if position is not None and position.current_step_id:
            current_step = position.step_by_id(position.current_step_id)
            if current_step is not None and current_step.mode_id == departing_mode_id:
                advanced_position = advance_step(
                    position,
                    current_step.step_id,
                    result_preview=rationale,
                ).model_copy(update={"mode_id": target_stage})
                if updater is not None:
                    updater(advanced_position)
        elif position is not None and position.declared_steps:
            first_step = position.declared_steps[0]
            if first_step.mode_id == target_stage and updater is not None:
                advanced_position = advance_step(
                    position,
                    first_step.step_id,
                    result_preview=rationale,
                ).model_copy(update={"mode_id": target_stage})
                updater(advanced_position)
    except Exception as exc:  # pylint: disable=broad-except
        log.warning("workflow position advancement failed: %s", exc)


def _resolve_mode_model_pin(
    *,
    target_stage: str,
    target_mode_config: Any,
    resolve_model: Callable[[str], Any] | None,
    log: logging.Logger,
) -> tuple[str, Any] | None:
    """Resolve the per-mode model pin for a mode the kernel enters itself.

    Used for a mid-turn handoff target and for an unpinned turn entry
    (delegate/fork children, which the host never routes through
    ``model_alias_for_mode``). Precedence mirrors the host entry path
    (``model_alias_for_mode`` + ``ModelManifest.resolve``):
    ``mode_models[target]`` wins, the mode's authored ``default_model``
    next, then the ``default`` mode's pin — the host's ``resolve_model``
    seam implements the mode-pin precedence. Returns ``(ref, model_def)``
    for the first candidate that resolves, or ``None`` when nothing
    resolves or no seam is wired. Never raises: a pin that cannot resolve
    must not fail an otherwise valid handoff.
    """
    if resolve_model is None:
        return None
    candidates = (
        target_stage,
        str(getattr(target_mode_config, "default_model", "") or ""),
        "default",
    )
    for ref in candidates:
        if not ref.strip():
            continue
        try:
            resolved = resolve_model(ref)
        except Exception:  # pylint: disable=broad-except
            # A host seam may raise on an unknown ref (the runtime's
            # ``resolve_model`` raises ValueError when the manifest maps
            # neither a mode pin nor a model id) — treat it as
            # "candidate does not resolve" and try the next one.
            continue
        if resolved is not None:
            if ref != target_stage:
                log.debug(
                    "mode model pin: mode '%s' resolved via '%s' -> %s",
                    target_stage,
                    ref,
                    getattr(resolved, "model_id", ref),
                )
            return ref, resolved
    return None


def _apply_mode_routing_context(
    *,
    state: _TurnState,
    mode_id: str,
    mode_config: Any,
    resolve_model: Callable[[str], Any] | None,
    log: logging.Logger,
    at_handoff: bool,
) -> None:
    """Establish the active mode's routing context on ``_TurnState``.

    Single writer for the mode-scoped router inputs: the active mode id,
    the mode's required capabilities, and the per-mode model pin. Called
    once at turn entry (loop setup) and again on every successful
    mid-turn handoff, so every reader — the per-iteration
    ``RouterRequest`` (``route.mode_id`` / ``route.required_capabilities``),
    the per-iteration model-resolution closure (``state.mode_model_def``),
    and the per-mode usage attribution (``state.active_mode_id``) — sees
    the mode the turn is *currently* in instead of a loop-setup-captured
    entry value (the 2026-10-08 staleness family).

    ``at_handoff`` gates the model re-resolution: at entry the caller has
    already resolved the entry pin (and run the pre-gate router escalation
    against it), so re-resolving would double-call the host seam; on a
    handoff the pin must follow the target mode. The re-resolution never
    raises and a target pin that cannot resolve keeps the current model.
    """
    state.active_mode_id = mode_id
    state.required_capabilities = tuple(getattr(mode_config, "required_capabilities", ()) or ())
    if not at_handoff:
        return
    resolved = _resolve_mode_model_pin(
        target_stage=mode_id,
        target_mode_config=mode_config,
        resolve_model=resolve_model,
        log=log,
    )
    if resolved is not None:
        state.mode_model_def = resolved[1]


class _MidTurnHandoffOutcome(NamedTuple):
    """The ordered result of the mid-turn mode handoff (Case B).

    Positional order is load-bearing: the dispatch loop unpacks it positionally.
    """

    mode_id: str
    mode_config: Any
    ctx: Any
    tool_output: str
    tool_schemas: list[dict[str, Any]]
    capability_manifest: CapabilityManifest
    routing_hint: str
    chain_advance_guidance: str
    pending_yield: YieldAction | None
    handoff_to: str | None
    entry_output: str


def _swap_base_for_handoff(
    *,
    sys_segments: SystemPromptSegments,
    hooks: TurnHooks,
    assemble_system: Callable[[str, str | None], str],
    target_stage: str,
) -> str:
    """Return the post-handoff stable base, mutating segments in place.

    With ``assemble_system_prompt_parts`` wired and a factored S0/S1
    registry, only the mode tail (S1) is rewritten and the flattened
    factored base is returned: the invariant head (S0: harness +
    session + customizations) keeps its bytes and its provider cache
    across the handoff (docs/design-safe-handoff-prompt-layout.md).
    Otherwise the merged base replaces the stable segment wholesale,
    exactly as before (``clear_base`` keeps the pre-segment bare-mode
    behavior for an intro-less target). Dynamics are cleared either
    way; the caller re-adds the new mode's routing hint below.
    """
    target_mode_instruction = get_mode_system_intro(target_stage)
    merged_base = assemble_system(target_mode_instruction, None)
    sys_segments.clear_dynamic(N_ROUTING_HINT)
    sys_segments.clear_dynamic(N_HANDOFF_CONTEXT)
    parts_hook = hooks.context.assemble_system_prompt_parts
    if parts_hook is not None and sys_segments.has_factored_base():
        _, mode_tail = parts_hook(target_mode_instruction, None)
        sys_segments.replace_mode_tail(mode_tail)
        return sys_segments.flatten()
    if merged_base.strip():
        sys_segments.replace_base(merged_base)
    else:
        sys_segments.clear_base()
    return merged_base


async def _execute_mid_turn_handoff(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    target_stage: str,
    rationale: str,
    tool_call_id: str,
    delegated_goal: str,
    context_payload: str,
    ledger: CallLedger,
    execution_policy: ExecutionPolicy | None,
    turn_budget: TurnBudget | None,
    routing_ctx: RoutingContext,
    pool: MCPToolPool,
    preferred_model_id: str | None,
    suppress_routing_hint: bool,
    capability_manifest: CapabilityManifest,
    routing_hint: str,
    chain_advance_guidance: str,
    pending_yield: YieldAction | None,
    yield_policy_override: YieldPolicy | None,
    hint_override_limit: int,
    max_handoffs_per_turn: int,
    ctx: Any,
    build_entry_ctx: Callable[..., Any],
    sys_segments: SystemPromptSegments,
    messages: list[dict[str, Any]],
    assemble_system: Callable[[str, str | None], str],
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    log: logging.Logger,
    live_mode_config: Any = None,
    live_tool_schemas: list[dict[str, Any]] | None = None,
) -> _MidTurnHandoffOutcome:
    """Execute the mid-turn mode handoff (Case B of ``transition_stage``).

    Swaps the system prompt base for the target mode, builds the structured
    handoff context, rebuilds the tool surface and capability manifest, runs
    the target mode's entry operations (with plan resume-awareness and the
    kernel-driven next-handoff contract), patches ``ctx.mode_id``, runs the
    target's mid-turn pre-turn operations, and recomputes the post-handoff
    routing hint. Returns ``(mode_id, mode_config, ctx, tool_output,
    tool_schemas, capability_manifest, routing_hint, chain_advance_guidance,
    pending_yield, handoff_to, entry_output)``.
    """
    entry_output = ""
    handoff_to: str | None = None
    # The reject branches (target not routable, target mode unknown) keep
    # the mode the turn is in: its live config and schema list are returned
    # unchanged. A rejected handoff returning a wiped ``[]`` surface let a
    # rejected self-transition (the 2026-12-06 turn 1442 convergence
    # regression: nudged to "call transition_stage", the model named its
    # own mode, and the rejection silently stripped all 42 offered tools)
    # leave the turn running against an empty tool surface it could only
    # hallucinate against — 16 more iterations of unoffered "tool calls",
    # failed edits, and a mid-investigation 54-char ending.
    mode_config: Any = live_mode_config
    tool_schemas: list[dict[str, Any]] = list(live_tool_schemas or [])
    routing_targets = get_routing_targets(mode_id)
    # Reject any target outside the current mode's routing targets. This
    # subsumes the self-transition case: ``synthesize_routing_transitions``
    # builds every routable mode's target list as ``[m for m in routable_ids
    # if m != mode_id]``, so a mode is never in its own targets. A former
    # ``and target_stage != "default"`` carve-out exempted ``default`` here,
    # which made ``default`` -> ``default`` the one self-transition the gate
    # let through; it is redundant for every other target, since ``default``
    # is routable and therefore already listed in every other mode's targets.
    # Approval resumption does not need the exemption: it re-enters the mode
    # that owns the pending approval directly (carrying that mode as
    # ``handoff_to``) and never traverses this function.
    if target_stage not in routing_targets:
        tool_output = (
            f"Mode handoff not allowed: '{mode_id}' cannot transition to '{target_stage}'."
        )
    else:
        # Mid-turn mode switch: swap system prompt + tool surface
        target_mode_config = get_workflow_catalog().get(target_stage)
        if target_mode_config is None:
            tool_output = f"Target mode '{target_stage}' not found."
        else:
            # Swap system prompt for the post-handoff mode; with a
            # factored base (``assemble_system_prompt_parts`` wired)
            # only the mode tail is rewritten, so the invariant head's
            # provider cache survives the handoff
            # (docs/design-safe-handoff-prompt-layout.md). Dynamics are
            # cleared inside; the new mode's routing hint is re-added
            # below as a dynamic segment.
            _new_base = _swap_base_for_handoff(
                sys_segments=sys_segments,
                hooks=hooks,
                assemble_system=assemble_system,
                target_stage=target_stage,
            )
            messages[0] = {
                "role": "system",
                "content": _new_base,
            }
            # ── Structured handoff context ───────────────
            # Built and injected by ``_build_structured_handoff_context``
            # (chain position, remaining steps, plan block, current task,
            # provided context, and the terminal-step directive).
            _advance_turn_plan_position(state=state, target_stage=target_stage)
            _build_structured_handoff_context(
                state=state,
                hooks=hooks,
                mode_id=mode_id,
                query=query,
                target_stage=target_stage,
                target_mode_config=target_mode_config,
                delegated_goal=delegated_goal,
                context_payload=context_payload,
                sys_segments=sys_segments,
                messages=messages,
                log=log,
            )
            # Rebuild tool schemas for the new mode via
            # the same assembler Phase 1 used. Resolve the
            # yield policy exactly as Phase 1 does
            # (override wins, else the target mode's
            # authored policy) so the rebuilt surface
            # advertises (or omits) ``yield`` identically
            # to a turn that started in this mode —
            # previously the rebuild never added
            # ``yield``, so a mode handed off mid-turn
            # silently lost the ability to ask.
            tool_schemas = await _rebuild_tool_schemas_for_mode(
                target_stage,
                target_mode_config,
                pool=pool,
                yield_policy=_resolve_yield_policy(target_mode_config, yield_policy_override),
                active_pack_owner_ids=hooks.services.active_pack_owner_ids,
            )
            # Recompile capability manifest for new surface and refresh
            # this turn's user-message capability block in one seam (the
            # helper owns both: the block must match the rebuilt schema).
            capability_manifest = _recompile_manifest_and_refresh_user(
                state=state,
                hooks=hooks,
                query=query,
                tool_schemas=tool_schemas,
                target_stage=target_stage,
                target_mode_config=target_mode_config,
                messages=messages,
                log=log,
            )
            # ── Routing context follows the mode the turn is in ────
            # Single writer for the active-mode router inputs: the
            # active mode id, required capabilities, and the per-mode
            # model pin re-resolution (the 2026-10-08 staleness
            # family: without this, post-handoff iterations kept the
            # entry mode's model, ``route.mode_id`` kept reporting the
            # entry mode, and usage attribution billed the target
            # mode's completions to the entry mode).
            _apply_mode_routing_context(
                state=state,
                mode_id=target_stage,
                mode_config=target_mode_config,
                resolve_model=hooks.models.resolve_model,
                log=log,
                at_handoff=True,
            )
            _refresh_mode_capability_budget(
                state=state,
                hooks=hooks,
                mode_id=target_stage,
                turn_budget=turn_budget,
                log=log,
            )
            # Phase 8: the completion contract follows
            # the mode the turn is actually in —
            # refresh the action-tool set so the
            # parent-turn receipt check (Phase 3)
            # evaluates the handoff target, not the
            # entry mode.
            try:
                state.action_tool_ids = mode_completion_effects(
                    target_stage,
                    mcp_pool=pool,
                )
            except Exception:  # pylint: disable=broad-except
                state.action_tool_ids = set()
            # Action modes (e.g. search) run entry operations that produce
            # the mode's output; the execution (plan resume-awareness,
            # kernel-driven next handoff, and plan-failure contracts) lives
            # in ``_run_handoff_entry_operations``.
            entry_output = await _run_handoff_entry_operations(
                state=state,
                hooks=hooks,
                query=query,
                target_stage=target_stage,
                target_mode_config=target_mode_config,
                ctx=ctx,
                ledger=ledger,
                execution_policy=execution_policy,
                routing_ctx=routing_ctx,
                preferred_model_id=preferred_model_id,
                pool=pool,
                log=log,
            )
            # Update runtime state. The ctx built in
            # Phase 1 carries the *entry* mode_id, so
            # post-handoff operation/tool dispatches
            # (op_ctx = ctx.model_copy(...), _to_tool_context)
            # would inherit the stale mode and be rejected
            # by execute_operation / execute_tool with
            # "... is not allowed for mode '<entry>'".
            # Patch ctx.mode_id so subsequent dispatches
            # authorize against the new mode.
            state.departed_modes.append(mode_id)
            mode_id = target_stage
            mode_config = target_mode_config
            handoff_to = target_stage
            # Apply the unified routing side effects
            # (per-step counter reset, forced-enforcer
            # clear, coordinator save) via the single
            # applier — Phase 3. The chain_satisfied
            # accumulation happens below at the hint
            # recomputation site, which owns the
            # catalog read for the target's intents.
            apply_routing(
                target=target_stage,
                source="model_tool_call",
                mode_id=mode_id,
                state=state,
                hooks=hooks,
                ctx=routing_ctx,
                rationale=rationale,
                log=log,
            )
            try:
                ctx = ctx.model_copy(update={"mode_id": target_stage})
            except Exception:  # pylint: disable=broad-except
                # Fallback for non-pydantic ctx shapes.
                try:
                    ctx.mode_id = target_stage
                except Exception:  # pylint: disable=broad-except
                    log.warning(
                        "Could not update ctx.mode_id after "
                        "handoff to '%s'; post-handoff "
                        "operations may be mis-authorized.",
                        target_stage,
                    )
            # Commit durable workflow progress before recomputing the
            # post-handoff hint. Otherwise the hint reads the departing
            # step and synthesizes a transition back to it on the next
            # iteration.
            _advance_handoff_workflow_position(
                hooks=hooks,
                departing_mode_id=state.departed_modes[-1],
                target_stage=target_stage,
                query=query,
                rationale=rationale,
                routing_hint=routing_hint,
                log=log,
            )
            # ── Mid-turn pre-turn operations ────────────
            # through the ONE pre-turn operations runner; the
            # handoff wrapper owns only the origin difference
            # (no briefing is consumed mid-turn).
            await _run_handoff_pre_turn_operations(
                mode_id=target_stage,
                build_entry_ctx=build_entry_ctx,
                ledger=ledger,
                execution_policy=execution_policy,
                log=log,
            )
            # ── Chained-handoff hint recomputation ──
            # Live in ``_compute_post_handoff_hint``
            # (chain accumulation, plan-driven next-step
            # hint, do-the-work backstop) and
            # ``_apply_post_handoff_hint_guards``
            # (suppression guards, chain-advance
            # guidance, forced-action refresh).
            (
                routing_hint,
                chain_advance_guidance,
                pending_yield,
            ) = await _apply_post_handoff_hint_guards(
                hooks=hooks,
                state=state,
                target_stage=target_stage,
                target_mode_config=target_mode_config,
                yield_policy_override=yield_policy_override,
                hint_override_limit=hint_override_limit,
                post_handoff_hint=_compute_post_handoff_hint(
                    state=state,
                    hooks=hooks,
                    query=query,
                    target_stage=target_stage,
                    target_mode_config=target_mode_config,
                    capability_manifest=capability_manifest,
                    preferred_model_id=preferred_model_id,
                    suppress_routing_hint=suppress_routing_hint,
                    pool=pool,
                    log=log,
                ),
                routing_hint=routing_hint,
                chain_advance_guidance=chain_advance_guidance,
                pending_yield=pending_yield,
                query=query,
                sys_segments=sys_segments,
                messages=messages,
                log=log,
            )
            tool_output = f"Handed off to mode: {target_stage}." + (
                f" {_rationale_label(tool_call_id)}: {rationale}" if rationale else ""
            )
            if entry_output:
                tool_output += f"\n\nEntry operation results:\n{entry_output}"
    return _MidTurnHandoffOutcome(
        mode_id,
        mode_config,
        ctx,
        tool_output,
        tool_schemas,
        capability_manifest,
        routing_hint,
        chain_advance_guidance,
        pending_yield,
        handoff_to,
        entry_output,
    )


async def _force_final_content_completion(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    content: str,
    content_source: str,
    messages: list[dict[str, Any]],
    effective_model_def: Any,
    complete: Callable[..., Awaitable[Any]],
    record_model_usage: Callable[..., None],
    log: logging.Logger,
    deadline_s: float | None = None,
) -> tuple[str, str]:
    """Force one final no-tools completion when the loop exited with no content.

    The loop exited due to ``max_tool_iterations`` while the model was still
    calling tools. Force one final no-tools completion so the model
    synthesizes its findings into a coherent response instead of the
    generic "did not produce a final response" fallback. Falls back to
    that generic message when the forced completion also returns empty.
    Returns ``(content, content_source)``.

    ``deadline_s`` bounds the completion by the turn budget's remaining wall
    time (0.0 = unbounded): the forced final is not worth dying for, and an
    outer cancel that lands inside it discards the whole turn's work (the
    2026-10-21 delegate incident — the child's edits were already applied
    when the registry's hard cancel cut the finalization tail).
    """
    # The loop exited due to max_tool_iterations while the model was
    # still calling tools. Force one final no-tools completion so the
    # model synthesizes its findings into a coherent response instead
    # of the generic "did not produce a final response" fallback.
    final_reasoning_tokens = 0
    final_tail_caveat = ""
    try:
        final_completion = await _bound_by_wall_deadline(
            complete(
                messages=messages,
                model_def=effective_model_def,
                max_tokens=_turn_completion_max_tokens(effective_model_def),
                temperature=0.4,
                tools=None,
            ),
            deadline_s,
        )
        # Tail-quote extractor at this user-facing site: a reasoning
        # model that burned its budget on the forced final call
        # surfaces a labeled quote of its thinking tail instead of
        # raw thought presented as the answer. ``completion_content``
        # remains the canonical fold for parsers/history.
        final_visible, final_tail_caveat = reasoning_tail_excerpt(final_completion)
        if final_visible:
            content = final_visible
            content_source = ""
            final_usage = _extract_completion_usage(final_completion)
            final_reasoning_tokens = final_usage.reasoning_tokens or 0
            final_cost, final_provider_cost = _resolve_call_cost(
                effective_model_def=effective_model_def,
                usage=final_usage,
                prompt_tokens=_nullable_int_fn(final_usage.prompt_tokens),
                completion_tokens=_nullable_int_fn(final_usage.completion_tokens),
                cached_tokens=_nullable_int_fn(final_usage.cached_tokens),
                cache_creation_tokens=_nullable_int_fn(final_usage.cache_creation_tokens),
            )
            state.total_prompt_tokens += final_usage.prompt_tokens or 0
            state.total_completion_tokens += final_usage.completion_tokens or 0
            state.total_tokens += final_usage.total_tokens or 0
            state.total_cached_tokens += final_usage.cached_tokens or 0
            state.total_cache_creation_tokens += final_usage.cache_creation_tokens or 0
            state.total_duration_ms += final_usage.duration_ms or 0.0
            record_model_usage(
                effective_model_def,
                p=final_usage.prompt_tokens,
                c=final_usage.completion_tokens,
                t=final_usage.total_tokens,
                ct=final_usage.cached_tokens,
                rt=final_usage.reasoning_tokens,
                cc=final_usage.cache_creation_tokens,
                d=final_usage.duration_ms,
                lat=final_usage.latency_ms,
            )
            _publish_token_usage_fn(
                hooks.context_seams.event_bus,
                _build_token_usage_event_fn(
                    provider=str(getattr(effective_model_def, "provider", "") or ""),
                    model_id=str(getattr(effective_model_def, "model_id", "") or ""),
                    prompt_tokens=final_usage.prompt_tokens,
                    completion_tokens=final_usage.completion_tokens,
                    total_tokens=final_usage.total_tokens,
                    cached_tokens=final_usage.cached_tokens,
                    reasoning_tokens=final_usage.reasoning_tokens,
                    cache_creation_tokens=final_usage.cache_creation_tokens,
                    duration_ms=final_usage.duration_ms,
                    latency_ms=final_usage.latency_ms,
                    cost_usd=final_cost,
                    provider_cost_usd=final_provider_cost,
                    request_id=str(getattr(final_completion, "request_id", "") or ""),
                    mode_id=mode_id,
                    turn_index=hooks.identity.turn_index,
                    turn_id=hooks.identity.turn_id or None,
                    call_site="forced_final",
                    conversation_id=hooks.identity.conversation_id,
                    user_slug=hooks.identity.user_slug,
                    thread_store_slug=hooks.identity.thread_store_slug,
                    surface_id=str(hooks.identity.surface_id or ""),
                    metric_origins=dict(getattr(final_usage, "metric_origins", None) or {}),
                    effective_model_data_source=(
                        str(x)
                        if (x := getattr(effective_model_def, "effective_model_data_source", None))
                        else None
                    ),
                    effective_model_data_version=(
                        str(x)
                        if (x := getattr(effective_model_def, "effective_model_data_version", None))
                        else None
                    ),
                ),
            )
        else:
            log.warning(
                "iteration-cap final completion also returned empty "
                "content (mode=%s, finish_reason=%s, reasoning_tokens=%d); "
                "falling back to generic message",
                mode_id,
                getattr(final_completion, "finish_reason", "unknown"),
                final_reasoning_tokens,
            )
    except Exception as exc:  # pylint: disable=broad-except
        log.warning("state.iteration-cap final completion failed: %s", exc)
    if not content:
        content = "The model did not produce a final response."
    elif content_source == REASONING_TAIL_CONTENT_SOURCE and final_tail_caveat:
        content = final_tail_caveat

    return content, content_source


def _structured_operation_failure_context(state: _TurnState) -> list[str]:
    """Extract structured failure context from the last ``OperationResult.extra``.

    Surfaces *why* the last in-process operation kept failing (e.g. "truncated
    after 3 continuation attempts, finish_reason=length") rather than just the
    model-facing summary string.
    """
    _op_ctx_parts: list[str] = []
    if state.last_operation_result is not None:
        _op_extra = getattr(state.last_operation_result, "extra", {}) or {}
        _cont = _op_extra.get("continuation") if isinstance(_op_extra, dict) else None
        if isinstance(_cont, dict) and _cont.get("was_truncated"):
            _attempts = _cont.get("attempts", 0)
            _finish = _cont.get("final_finish_reason", "unknown")
            _op_ctx_parts.append(
                f"truncated after {_attempts} continuation attempt(s) (finish_reason={_finish})"
            )
        _trunc = _op_extra.get("truncated") if isinstance(_op_extra, dict) else None
        if _trunc and not _op_ctx_parts:
            _op_ctx_parts.append("persisted truncated")
        _lint = _op_extra.get("lint_warnings") if isinstance(_op_extra, dict) else None
        if _lint:
            _op_ctx_parts.append(f"{_lint} lint warning(s)")
    return _op_ctx_parts


def _build_cap_pause_diagnostic(
    *,
    state: _TurnState,
    mode_id: str,
    cap_pause_reason: str,
    log: logging.Logger,
) -> str:
    """Build the stuck-in-stage cap-pause diagnostic content.

    The stuck-in-stage cap (NOT an operator signal) broke the loop before
    the model call. Surface a diagnostic so the user knows why the turn
    paused and can redirect, including the last tool call and a snippet of
    its result (plus structured ``OperationResult.extra`` context) so the
    user can see *why* the model was stuck. Returns  when no cap reason
    is set (the caller falls through to the other empty-content paths).
    """
    content = ""
    _last_tool_name = ""
    if cap_pause_reason:
        # Build a richer diagnostic: include the last tool call and a
        # snippet of its result so the user can see *why* the model was
        # stuck (e.g. "markdown_forge_document kept returning truncated
        # documents" or "read_file failed: file not found"). The last
        # receipt's capability_id names the tool; ``last_tool_result_text``
        # carries its output (truncated for the diagnostic).
        _last_tool_name = ""
        if state.effect_receipts:
            _last_tool_name = (
                state.effect_receipts[-1].capability_id
                if hasattr(state.effect_receipts[-1], "capability_id")
                else ""
            )
        _why_clause = ""
        if _last_tool_name:
            _why_clause = f" The last tool I called was `{_last_tool_name}`"
            # When the last dispatch was an in-process operation,
            # surface structured context from ``OperationResult.extra``
            # so the user sees *why* it kept failing; lives in
            # ``_structured_operation_failure_context``.
            _op_ctx_parts = _structured_operation_failure_context(state)
            if _op_ctx_parts:
                _why_clause += f" which returned: {'; '.join(_op_ctx_parts)}"
            _why_clause += "."
        content = (
            f"I've hit my iteration budget in {mode_id} "
            f"({cap_pause_reason}).{_why_clause} "
            f"Every tool call and result from this turn is kept in the thread log. "
            f"I've paused so you can redirect me — reply with instructions "
            f"or a correction and I'll resume from here."
        )
        log.info(
            "turn loop: surfacing cap-pause diagnostic (mode=%s, reason=%s, last_tool=%s)",
            mode_id,
            cap_pause_reason,
            _last_tool_name,
        )
    return content


def _build_provider_quota_diagnostic(
    *,
    state: _TurnState,
    mode_id: str,
    log: logging.Logger,
) -> str:
    """Build the provider-quota finalization diagnostic.

    The turn broke when the provider refused the iteration's model call
    with a 429 quota/rate failure (``state.provider_quota_exhausted``), not
    because the model finished or a budget fired. Same shape as the
    stream-stall diagnostic: name the real cause plus the partial work the
    earlier iterations produced, so the operator can redirect and the
    follow-up turn's model can read in the thread what was already done
    (the 2026-10-31 00:48 incident: the uncaught 429 erased the turn's
    receipts and thread entry).
    """
    _last_tool_name = ""
    if state.effect_receipts:
        _last = state.effect_receipts[-1]
        _last_tool_name = str(getattr(_last, "capability_id", "") or "")
    content = (
        f"The provider hit a quota or rate limit and refused the model call "
        f"({state.provider_quota_detail or 'provider 429'}) "
        f"in {mode_id} at iteration {state.iteration}. "
        f"I did {state.total_tool_calls} tool call(s) before the refusal"
        + (f"; the last was `{_last_tool_name}`" if _last_tool_name else "")
        + ". Work up to here is preserved in the thread. "
        "Reply to resume once the provider has capacity."
    )
    log.info(
        "turn loop: surfacing provider-quota diagnostic (mode=%s, iteration=%d, "
        "tool_calls=%d, last_tool=%s)",
        mode_id,
        state.iteration,
        state.total_tool_calls,
        _last_tool_name,
    )
    return content


def _build_stream_stall_diagnostic(
    *,
    state: _TurnState,
    mode_id: str,
    log: logging.Logger,
) -> str:
    """Build the provider-stream-stall finalization diagnostic.

    The turn broke when the provider stream went silent past
    ``stream_idle_timeout_s`` (``state.stream_stalled``), not because the
    model finished or a budget fired. Surface that cause honestly plus the
    partial work the earlier iterations produced, so the operator can
    redirect and the follow-up turn's model can read in the thread what
    was already done.
    """
    _last_tool_name = ""
    if state.effect_receipts:
        _last = state.effect_receipts[-1]
        _last_tool_name = str(getattr(_last, "capability_id", "") or "")
    content = (
        f"The provider stream went silent and the idle watchdog aborted "
        f"the generation ({state.stream_stall_detail or 'idle timeout'}) "
        f"in {mode_id} at iteration {state.iteration}. "
        f"I did {state.total_tool_calls} tool call(s) before the stall"
        + (f"; the last was `{_last_tool_name}`" if _last_tool_name else "")
        + ". Work up to here is preserved in the thread. "
        "Reply to resume — I'll pick up from the last completed step."
    )
    log.info(
        "turn loop: surfacing stream-stall diagnostic (mode=%s, iteration=%d, "
        "tool_calls=%d, last_tool=%s)",
        mode_id,
        state.iteration,
        state.total_tool_calls,
        _last_tool_name,
    )
    return content


def _yield_fallback_question(
    *,
    state: _TurnState,
    yield_policy: YieldPolicy,
    max_tool_iterations: int,
) -> tuple[str, str]:
    """Build the empty-final-completion fallback question honestly.

    The budget claim is only true when the iteration cap actually fired; an
    empty final completion at iteration N of N (the 2026-08-30
    remote-box relapse: kimi-k3:cloud returned empty visible content on
    1-2 model calls) must NOT be labeled "I've hit my iteration budget" —
    that fabricated claim is persisted to the thread, the model later
    reads it back (via the thread manifest or the lisa-thread MCP server)
    as ground truth, and the pattern re-fires every turn. An authored
    ``yield_policy.default_question`` still wins in both branches.
    """
    if state.iteration >= max_tool_iterations:
        return (
            yield_policy.default_question
            or "I've hit my iteration budget for this turn. How would you like me to proceed?",
            f"iteration cap {max_tool_iterations} reached with no final content",
        )
    return (
        yield_policy.default_question
        or (
            "The model returned an empty response before reaching "
            "any budget limit. How would you like me to proceed?"
        ),
        (
            f"empty final completion at iteration "
            f"{state.iteration} of {max_tool_iterations} — budget "
            f"not exhausted; check the provider response "
            f"(finish_reason/reasoning extraction)"
        ),
    )


def _resolve_provider_failure_diagnostic(
    *,
    state: _TurnState,
    mode_id: str,
    log: logging.Logger,
) -> str | None:
    """Return the provider-failure finalization diagnostic, or ``None``.

    Covers the two graceful-finalize provider failures caught by
    ``_iteration_completion_or_expiry``: a stream that went silent past
    ``stream_idle_timeout_s`` (``state.stream_stalled``) and a 429
    quota/rate refusal (``state.provider_quota_exhausted``). Both end the
    turn with an honest diagnostic instead of a rescue model call (the
    provider already failed once) or an escape that would discard the
    turn's receipts.
    """

    if getattr(state, "stream_stalled", False):
        return _build_stream_stall_diagnostic(state=state, mode_id=mode_id, log=log)
    if getattr(state, "provider_quota_exhausted", False):
        return _build_provider_quota_diagnostic(state=state, mode_id=mode_id, log=log)
    return None


def _render_fork_outcome_summary(fork_results: list[Any]) -> str:
    """Render the fan-out digest for a parent that cannot synthesize.

    Used when the loop broke on fork results with no model call to fold
    them (terminal dispatch failure, budget out). Per child: status, the
    write receipts it landed (verifiable work), and its partial output.
    A child whose output came from a reasoning-only completion is labeled
    as thinking, not a response.
    """
    lines: list[str] = ["## Fork fan-out outcome"]
    for result in fork_results:
        lines.append("")
        lines.append(f"### {result.target.mode_id} — status: `{result.status}`")
        _write_receipt_ids = [
            r.get("capability_id", "")
            for r in (result.effect_receipts or [])
            if str(r.get("effect", "")) in ("write", "external_write") and r.get("artifact_id")
        ]
        if _write_receipt_ids:
            lines.append(
                "- **Verified writes**: "
                + ", ".join(f"`{_rid}`" for _rid in _write_receipt_ids)
                + " — this work is real; verify and continue it rather than re-creating it."
            )
        if result.error_message:
            lines.append(f"- **Cause**: {result.error_message}")
        output = (result.output_text or "").strip()
        if output:
            lines.append("- **Output**:")
            lines.append(output)
    return "\n".join(lines)


async def _resolve_empty_turn_content(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    mode_config: Any,
    yield_policy_override: YieldPolicy | None,
    max_tool_iterations: int,
    content: str,
    content_source: str,
    cap_pause_reason: str,
    pending_yield: YieldAction | None,
    pending_operator_exit: str,
    transitioned_to: str | None,
    routing_hint: str,
    messages: list[dict[str, Any]],
    effective_model_def: Any,
    complete: Callable[..., Awaitable[Any]],
    record_model_usage: Callable[..., None],
    log: logging.Logger,
    deadline_s: float | None = None,
) -> tuple[str, str, bool, YieldAction | None]:
    """Resolve the turn's final content when the loop broke with none.

    Priority: the provider-failure diagnostics, the fork fan-out outcome
    digest (the loop broke on fork results before any model call could
    fold them), the cap-pause diagnostic (the stuck-in-stage cap, NOT an
    operator signal), the operator exit (no content by design), a pending
    yield's question, the yield-policy fallback question (honest about
    whether the budget actually fired), and finally the legacy forced
    no-tools completion so the model synthesizes its findings. Returns
    ``(content, content_source, yielded, pending_yield)``.
    """
    # ``yielded`` starts False; only the branches that actually surface a
    # yield question flip it (the original loop initialized it before the
    # branches — the cap-pause/operator-exit paths leave it False).
    _yielded = False
    if content:
        return content, content_source, _yielded, pending_yield
    provider_failure_content = _resolve_provider_failure_diagnostic(
        state=state, mode_id=mode_id, log=log
    )
    if provider_failure_content is not None:
        return provider_failure_content, content_source, _yielded, pending_yield
    # ── Fork fan-out outcome ────────────────────────────────────────
    # The loop broke on fork results before the model could read them
    # (terminal dispatch failure on any non-ok child). The turn 1258
    # incident (2026-11-13): a 3/5 fan-out — one child landed verified
    # write receipts, two were duds, two failed — surfaced as a bare
    # "Fork child turns failed ... Their results are unverified." line;
    # the successes and their write receipts were erased pre-model.
    # Render the per-child digest instead: statuses, verified writes,
    # and each child's partial output, so the operator (and the next
    # turn's model, rehydrating the thread) sees what actually happened.
    # A synthesis model call is NOT made here: the loop already broke on
    # the failed children, so a forced completion would re-plan with the
    # failures in hand — that is the NEXT turn's job against the persisted
    # digest, not this turn's.
    if state.fork_results and any(result.status != "ok" for result in state.fork_results):
        content = _render_fork_outcome_summary(state.fork_results)
    # ── Cap-pause diagnostic ────────────────────────────────────────
    # The stuck-in-stage cap (NOT an operator signal) broke the loop
    # before the model call. Surface a diagnostic so the user knows why
    # the turn paused and can redirect. This is NOT an operator-initiated
    # pause — the cap fired because the model was stuck in a loop (often
    # retrying a failing tool call). The diagnostic lets the user
    # intervene with the right path or instruction.
    # Built by ``_build_cap_pause_diagnostic`` (last-tool context
    # and structured operation context).
    if content:
        pass
    elif cap_pause_reason:
        content = _build_cap_pause_diagnostic(
            state=state,
            mode_id=mode_id,
            cap_pause_reason=cap_pause_reason,
            log=log,
        )
    # ── Operator exit with no content ──────────────────────────────
    # A PauseAction / StopAction / TerminateAction broke the loop before
    # the model call. The transport reads ``operator_exit`` to decide
    # prompt behavior; the operator exit is encoded in
    # ``terminated``. Do NOT synthesize a yield question — operator
    # exits do not surface a question (only model-emitted yields and
    # recovery stalls do). The cap-pause diagnostic above already set
    # ``content`` for the stuck-in-stage cap case, so skip the fallback
    # yield paths entirely when the cap diagnostic has already surfaced.
    elif getattr(state, "capability_limit_hit", False):
        pending_yield = YieldAction(
            question=(
                "I've reached a resource budget for this turn. How would you like me to proceed?"
            ),
            context="capability invocation limit reached",
        )
        content = pending_yield.question
        _yielded = True
    elif pending_operator_exit:
        content = ""
    elif pending_yield is not None:
        content = pending_yield.question
        _yielded = True
    elif (
        # The identical-batch breaker stopped a model that kept re-issuing
        # one unchanged tool call. Its results are already in ``messages``;
        # the forced synthesis below answers the user, a yield question
        # would not.
        not getattr(state, "repeated_tool_batch_tripped", False)
        and _resolve_yield_policy(mode_config, yield_policy_override).allowed
    ):
        _yield_policy = _resolve_yield_policy(mode_config, yield_policy_override)
        # Be honest about WHY the turn ended with no content. The budget
        # claim is only true when the iteration cap actually fired; an
        # empty final completion at iteration N of N (the 2026-08-30
        # remote-box relapse: kimi-k3:cloud returned empty visible
        # content on 1-2 model calls) must NOT be labeled "I've hit my
        # iteration budget" — that fabricated claim is persisted to the
        # thread, the model later reads it back (via the thread manifest
        # or the lisa-thread MCP server) as ground truth, and the
        # pattern re-fires every turn. An authored
        # ``yield_policy.default_question`` still wins in both branches.
        _fallback_question, _fallback_context = _yield_fallback_question(
            state=state,
            yield_policy=_yield_policy,
            max_tool_iterations=max_tool_iterations,
        )
        pending_yield = YieldAction(
            question=_fallback_question,
            context=_fallback_context,
            target_mode_id=_yield_policy.fallback_mode,
        )
        content = pending_yield.question
        _yielded = True
    else:
        # Action mode with no yield escape: preserve the legacy forced final.
        # Diagnostic: log why the loop exited with no usable content so this
        # class of failure is diagnosable without re-reading the full log.
        # Common exit causes: max_tool_iterations reached, a hard-failure
        # guard (entry_failed / handoff cap / fork no_tools) set ``content``,
        # or the model returned an empty/whitespace completion (often a
        # reasoning model whose visible answer landed in reasoning_content).
        log.warning(
            "turn loop exited with empty content mode=%s iteration=%d/%d "
            "tool_calls_total=%d handoffs=%d entry_failed=%s fork_no_tools=%s "
            "fork_yielded=%s transitioned_to=%s routing_hint=%s",
            mode_id,
            state.iteration,
            max_tool_iterations,
            state.total_tool_calls,
            state.handoff_count,
            state.entry_failed,
            bool(
                state.fork_results is not None
                and any(r.status == "no_tools" for r in state.fork_results)
            ),
            bool(
                state.fork_results is not None
                and any(r.status == "yielded" for r in state.fork_results)
            ),
            transitioned_to,
            bool(routing_hint),
        )
        # The loop exited due to max_tool_iterations while the model was
        # still calling tools. Force one final no-tools completion so the
        # model synthesizes its findings (``_force_final_content_completion``).
        content, content_source = await _force_final_content_completion(
            state=state,
            hooks=hooks,
            mode_id=mode_id,
            content=content,
            content_source=content_source,
            messages=messages,
            effective_model_def=effective_model_def,
            complete=complete,
            record_model_usage=record_model_usage,
            log=log,
            deadline_s=deadline_s,
        )
    return content, content_source, _yielded, pending_yield


def _track_handoff_and_guard_loops(
    *,
    state: _TurnState,
    mode_id: str,
    target_stage: str,
    routing_hint: str,
    hint_override_limit: int,
    max_handoffs_per_turn: int,
    log: logging.Logger,
) -> str:
    """Track hint overrides and enforce the max-handoff loop guard for one handoff.

    Hint-override tracking: when the model hands off to a target that differs
    from the routing hint's suggested target, it is overriding the hint. After
    ``hint_override_limit`` overrides the model has demonstrated its own
    routing judgment; continuing to inject hints is noise the model rationally
    routes around (the 2026-07-30 bounce: hint said ``discuss``, model went to
    ``ponder`` twice).

    Hard backstop against routing-hint loops: the ``chain_satisfied``
    accumulator is the primary breaker, but it depends on accurate
    pack-authored ``routing_intent_tags``. When attribution fails, the hint
    re-fires on every handoff with no end. Caps total handoffs and returns the
    loop-guard tool output ("" when the handoff may proceed).
    """
    _hint_suggested = _extract_hint_target(routing_hint)
    if _hint_suggested and target_stage and target_stage != _hint_suggested:
        state.hint_override_count += 1
        log.debug(
            "routing hint override: hint suggested %s, model chose %s (override_count=%d, cap=%d)",
            _hint_suggested,
            target_stage,
            state.hint_override_count,
            hint_override_limit,
        )
    state.handoff_count += 1
    if _handoff_cap_exceeded(state.handoff_count, max_handoffs_per_turn):
        log.warning(
            "routing hint loop guard: %d handoffs in turn (cap=%d); forcing final completion",
            state.handoff_count,
            max_handoffs_per_turn,
        )
        return (
            f"Routing loop guard: reached "
            f"{max_handoffs_per_turn} mode handoffs in "
            f"this turn without completing the chain. "
            f"Forcing a final response."
        )
    return ""


def _tool_batch_signature(tool_calls: list[dict[str, Any]]) -> str:
    """Return a canonical signature of a tool-call batch: names plus arguments.

    Arguments are re-serialized with sorted keys so key order and spacing
    differences in the model's JSON do not hide a repeat; call ids are
    ignored because the model mints fresh ones every iteration.
    """
    parts: list[str] = []
    for call in tool_calls:
        function = call.get("function") if isinstance(call, dict) else None
        function = function if isinstance(function, dict) else {}
        raw_args = function.get("arguments", "")
        try:
            args = json.dumps(
                json.loads(raw_args) if isinstance(raw_args, str) else raw_args,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            args = str(raw_args)
        parts.append(f"{function.get('name', '')}:{args}")
    return "\n".join(sorted(parts))


def _guard_repeated_tool_batch(
    *,
    state: _TurnState,
    tool_calls: list[dict[str, Any]],
    synthesized_forced: bool,
    messages: list[dict[str, Any]],
    log: logging.Logger,
) -> _LoopControl:
    """Refuse a tool-call batch the model keeps re-issuing unchanged.

    The same tools with the same arguments return the same results, so a
    repeat buys nothing while the loop burns its iteration budget (the
    2026-10-28 researcher loop re-ran one ``thread_read_recent`` +
    ``thread_search`` pair 33 times until killed — the one-shot read-loop
    nudge had already fired). ``max_identical_tool_batch_repeats`` repeats
    still dispatch; the next one is answered with refusals telling the model
    to answer from what it holds (a ``_RefuseToolBatch``); one further
    repeat stops the loop (a ``_StopLoop``) and the empty-content resolver
    forces a no-tools synthesis.
    Kernel-synthesized batches never count: the kernel, not the model,
    chose them. A limit of 0 disables the guard.
    """
    limit = _kernel_settings.max_identical_tool_batch_repeats
    if limit <= 0 or synthesized_forced or not tool_calls:
        return _DispatchToolBatch()
    signature = _tool_batch_signature(tool_calls)
    if signature == state.last_tool_batch_signature:
        state.identical_tool_batch_repeats += 1
    else:
        state.last_tool_batch_signature = signature
        state.identical_tool_batch_repeats = 0
        return _DispatchToolBatch()
    repeats = state.identical_tool_batch_repeats
    if repeats <= limit:
        return _DispatchToolBatch()
    refusal_text = (
        f"Not executed: this exact tool call was already made {repeats + 1} times in a "
        "row with identical arguments, and its result has not changed — the earlier "
        "results are above. Do not call it again. Answer now from the results you "
        "already have, or call a different tool if something is genuinely missing."
    )
    action: _LoopControl = (
        _RefuseToolBatch(refusal=refusal_text)
        if repeats == limit + 1
        else _StopLoop(reason="identical tool batch re-issued past its cap")
    )
    log.warning(
        "identical tool batch re-issued %d times in a row (cap=%d); %s",
        repeats,
        limit,
        "refusing it" if isinstance(action, _RefuseToolBatch) else "stopping the loop",
    )
    for call in tool_calls:
        function = call.get("function") if isinstance(call, dict) else None
        tool_msg: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": str(call.get("id") or ""),
            "name": str((function or {}).get("name") or ""),
            "content": refusal_text,
        }
        thought_signature = call.get("thought_signature") or (function or {}).get(
            "thought_signature"
        )
        if thought_signature:
            tool_msg["thought_signature"] = thought_signature
        messages.append(tool_msg)
    if isinstance(action, _StopLoop):
        state.repeated_tool_batch_tripped = True
    return action


def _deref_budget_refusal(
    *,
    state: _TurnState,
    tool_name: str,
    tool_arguments: Any,
    tool_def: Any,
) -> str:
    """Return a refusal text when repeated deref expansion exceeds budget.

    The guard intentionally keys off read-tool ``ref`` expansions and repeated
    refs, not tool names or languages, so it bounds churn without coupling to
    any specific workflow.
    """
    call_limit = _kernel_settings.max_dereference_calls_per_turn
    if call_limit <= 0:
        return ""
    deref_ref = dereference_ref_for_read(
        tool_name=tool_name,
        tool_arguments=tool_arguments,
        tool_def=tool_def,
    )
    if deref_ref is None:
        return ""
    projected_calls = state.dereference_calls + 1
    if projected_calls <= call_limit:
        return ""
    distinct = state.dereference_distinct_refs
    projected_distinct = len(distinct) + (0 if deref_ref in distinct else 1)
    projected_repeats = max(0, projected_calls - projected_distinct)
    repeat_limit = max(0, _kernel_settings.max_dereference_repeats_per_turn)
    if projected_repeats <= repeat_limit:
        return ""
    state.intra_turn_compaction.finish_now = True
    return (
        f"Not executed: dereference budget reached ({projected_calls} ref expansions this turn, "
        f"{projected_repeats} repeated ref expansions; cap={call_limit}, "
        f"repeat_cap={repeat_limit}). Do not expand more refs. Synthesize from the "
        "evidence already gathered, or call a different non-dereference tool if "
        "new evidence is genuinely missing."
    )


def _handle_truncated_tool_arguments(
    *,
    state: _TurnState,
    mode_id: str,
    tool_name: str,
    tool_arguments: Any,
    tool_call_id: str,
    ledger: CallLedger,
    messages: list[dict[str, Any]],
    log: logging.Logger,
) -> bool:
    """Refuse a dispatch whose arguments JSON was cut mid-payload.

    A completion cut mid-payload (``finish_reason='length'`` during a multi-KB
    ``write_file`` call) leaves the arguments JSON unparseable. Before this
    guard the translator returned ``{}`` and the tool DISPATCHED ANYWAY — the
    2026-09-23 finances incident: truncated ledger writes landed with
    ``ok: true`` receipts and no error anywhere in the loop. Refuses the
    dispatch and feeds an explicit tool error back so the model re-issues the
    call (typically in smaller chunks) instead of the tool silently executing
    missing parameters. Returns True when the guard fired (the caller
    ``continue``s to the next tool call).
    """
    if not is_truncated_tool_arguments(tool_arguments):
        return False
    log.warning(
        "tool call %r had unparseable (length-cut) arguments; "
        "refusing dispatch and returning an error to the model "
        "(mode=%s, iteration=%d)",
        tool_name,
        mode_id,
        state.iteration,
    )
    state.total_tool_calls += 1
    state.step_tool_calls += 1
    state.called_tool_names.add(tool_name)
    ledger.record(tool_name)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": (
                "Tool execution failed: the arguments for this call "
                "were truncated mid-payload (the completion hit its "
                "token limit before the arguments finished). The "
                "tool was NOT executed — nothing was written. "
                "Re-issue the call, splitting large payloads into "
                "smaller chunks."
            ),
        }
    )
    _track_consecutive_errors(
        tool_name=tool_name,
        dispatched_effect="write",
        dispatched_succeeded=False,
        op_result=None,
        tool_result=None,
        mcp_result=None,
        state=state,
    )
    return True


def _abort_synthesized_call_missing_params(
    *,
    state: _TurnState,
    mode_id: str,
    tool_name: str,
    tool_arguments: Any,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    log: logging.Logger,
) -> bool:
    """Abort a kernel-synthesized call that is missing every required parameter.

    A kernel-synthesized call (forced-action enforcer or do-the-work backstop)
    with empty arguments cannot succeed against an action tool that requires
    user-supplied params. Dispatching it raises a pydantic ValidationError,
    feeds the error back to the model, and the backstop can re-arm and loop —
    burning iterations on a call the kernel has no values to fill. This is
    the 2026-08-27 cloudservers misroute: the write-contract backstop
    synthesized ``cs_apply_cloud_init`` with ``{}``, it failed
    7-missing-required, re-armed, and looped while the user had asked to
    *leave* the topic.

    Routing-only syntheses (``transition_stage``, ``fork``) take
    optional/derived args and are never missing all required params, so they
    pass through unchanged. Returns True when the call was aborted (the
    caller ``break``s the turn with the model's prose — a turn that routed
    into a write-contract mode the user never requested should surface the
    model's answer, not fire a destructive action with empty params; a
    zero-dispatch turn also sets ``routing_misfire_prose`` so the post-loop
    completion contract surfaces the prose with the no-write footnote instead
    of the hard block).
    """
    if not _synthesized_call_missing_all_required(
        tool_name,
        tool_arguments,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
    ):
        return False
    log.warning(
        "synthesized call %s is missing all required "
        "parameters; aborting dispatch to avoid a guaranteed "
        "validation failure and backstop loop (mode=%s, "
        "iteration=%d) — routing misfire, surfacing model prose",
        tool_name,
        mode_id,
        state.iteration,
    )
    state.forced_action = None
    state.forced_work_tool = ""
    if state.total_tool_calls == 0:
        state.routing_misfire_prose = True
    return True


def _publish_routing_forced(
    *,
    hooks: TurnHooks,
    state: _TurnState,
    mode_id: str,
    forced_kind: str,
    forced_targets: list[str],
    non_compliant_dispatches: int,
    trigger: str,
    log: logging.Logger,
) -> None:
    """Publish one ``routing.forced`` row (fire-and-forget, never drops silently).

    Called on every forced-action synthesis (dispatch-override enforcer
    and empty-completion synthesizer). This is the enforcer's durable
    accountability record: what the kernel forced, which model trust tier
    put it in the enforcer's jurisdiction, and how many non-compliant
    dispatches accumulated first. Uses the shared ``schedule_telemetry_publish``
    so a failed publish is logged at WARNING (the ledger must not lose a
    row silently) and the turn never waits on telemetry.
    """
    event_bus = getattr(hooks, "context_seams", None)
    bus = getattr(event_bus, "event_bus", None) if event_bus is not None else None
    if bus is None:
        return
    model = state.effective_model
    schedule_telemetry_publish(
        bus,
        "routing.forced",
        {
            "mode_id": mode_id,
            "turn_index": hooks.identity.turn_index,
            "turn_id": hooks.identity.turn_id or None,
            "parent_turn_id": hooks.identity.parent_turn_id or None,
            "parent_dispatch_id": hooks.identity.parent_dispatch_id or None,
            "user_slug": hooks.identity.user_slug,
            "thread_store_slug": hooks.identity.thread_store_slug,
            "iteration": state.iteration,
            "kind": forced_kind,
            "targets": forced_targets,
            "non_compliant_dispatches": non_compliant_dispatches,
            "trigger": trigger,
            "expected_tool": "fork" if forced_kind == "fork" else "transition_stage",
            "model_id": str(getattr(model, "model_id", "") or ""),
            "model_cost_tier": str(getattr(model, "cost_tier", "") or ""),
            "model_reasoning": bool(getattr(model, "reasoning_model", False)),
            "model_structured_reliability": float(
                getattr(model, "structured_reliability", 0.0) or 0.0
            ),
        },
        source="turn_runner.routing_forced",
    )


def _enforce_forced_action_on_dispatch(
    *,
    hooks: TurnHooks,
    state: _TurnState,
    mode_id: str,
    query: str,
    tool_call: dict[str, Any],
    tool_name: str,
    tool_arguments: Any,
    batch_has_expected: bool,
    log: logging.Logger,
    count_non_compliant_batch: bool = True,
) -> tuple[str, Any]:
    """Override a non-compliant dispatch with the forced-action tool call.

    When the kernel has computed a deterministic routing decision
    (``state.forced_action``) and the model refuses to call the expected tool
    — instead burning iterations on read-only tools (``fetch_page``,
    ``web_search``) or returning empty completions — the kernel forces the
    action itself. The routing hint already encodes the decision; the model
    is the executor. When the executor won't execute a deterministic next
    step, the kernel takes over rather than begging via nudges (the 2026-07-27
    fork incident: 5 ``fetch_page`` calls then an empty completion; the
    2026-07-30 400k-token pre-plan tool-cycling burn; the 2026-08-07
    ``plan → remember → search`` stall where ``search`` never ran).

    Each model completion's non-compliant tool batch increments
    ``non_compliant_dispatches`` once. At the (trust-aware) cap the kernel
    synthesizes the expected call itself by overriding the first eligible
    tool call's name/arguments and letting the caller dispatch it. A batch
    that already contains the expected tool is compliant as a whole: the
    model did call it, so no sibling in that batch counts as a refusal.
    Mutates the current ``tool_call`` dict IN PLACE — it is the same object
    referenced by the assistant message already appended to ``messages``, so
    overriding ``function.name`` / ``function.arguments`` here keeps the
    assistant message and the tool result message consistent (the 2026-07-27
    follow-on: a fresh ``forced_fork_N`` id was rejected by the provider
    with ``tool_call_id not found``). Returns
    ``(tool_name, tool_arguments)`` — unchanged when the enforcer did not
    fire. The expected tool's calls reset the state and never trigger the
    enforcer.
    """
    _forced = state.forced_action
    if _forced is None or tool_name == _forced.expected_tool:
        return tool_name, tool_arguments
    # The model issued the expected tool somewhere in this same batch, so the
    # decision was executed. Judging a sibling call first made the outcome
    # depend on batch order: a parallel `bash_run` + `transition_stage` block
    # counted the bash call as a refusal, reached the cap, and synthesized a
    # "the model did not call transition_stage" handoff over a call the model
    # had in fact made (observed 2026-10-27T18:12Z). Do not increment here and
    # do not synthesize; the real call in the batch is dispatched on its own.
    if batch_has_expected:
        return tool_name, tool_arguments

    # Trust-Aware Enforcer Cap. Trusted models (frontier / reasoning /
    # high structured_reliability) are exempt from the enforcer entirely:
    # do not count the dispatch and do not synthesize. The lifecycle
    # resolver applies the same exemption via ``forced_action_exempt`` on
    # ``_TurnStateView`` — the two sites must agree or the weaker one
    # wins (the 2026-10-28 bug: trusted models exempt here but not in
    # the resolver, so the resolver force-transitioned them at cap=2).
    reliability = float(getattr(state.effective_model, "structured_reliability", 0.0) or 0.0)
    is_frontier = getattr(state.effective_model, "cost_tier", "") == "frontier"
    is_reasoning = getattr(state.effective_model, "reasoning_model", False)

    if is_frontier or is_reasoning or reliability >= _PLAN_MODEL_RELIABILITY_EXEMPT:
        return tool_name, tool_arguments

    if not count_non_compliant_batch:
        return tool_name, tool_arguments

    _forced.non_compliant_dispatches += 1
    effective_cap = _kernel_settings.forced_action_non_compliant_cap

    if _forced.non_compliant_dispatches < effective_cap:
        return tool_name, tool_arguments
    log.warning(
        "model refused to %s (mode=%s, iteration=%d, "
        "non_compliant_dispatches=%d); kernel forcing %s "
        "targets=%s",
        _forced.expected_tool,
        mode_id,
        state.iteration,
        _forced.non_compliant_dispatches,
        _forced.kind,
        _forced.targets,
    )
    _publish_routing_forced(
        hooks=hooks,
        state=state,
        mode_id=mode_id,
        forced_kind=_forced.kind,
        forced_targets=list(_forced.targets),
        non_compliant_dispatches=_forced.non_compliant_dispatches,
        trigger="dispatch_override",
        log=log,
    )
    if _forced.kind == "fork":
        tool_arguments = {
            "targets": [{"mode_id": mid, "query": query} for mid in _forced.targets],
        }
    else:
        tool_arguments = {
            "target_stage_id": _forced.targets[0],
            "rationale": (
                "Kernel-forced transition handoff: "
                f"{_forced.non_compliant_dispatches} non-compliant "
                f"dispatch(es) reached the cap with target '{_forced.targets[0]}' pending."
            ),
        }
    # Normalize the override to the provider's tool_call
    # shape. OpenAI wraps name/arguments inside a
    # ``function`` sub-dict; Ollama and other flat-shape
    # providers put them at the top level. ``openai_tool_call_to_mcp``
    # already handles both on read; this override path must
    # too, or it raises ``KeyError: 'function'`` for the
    # flat shape (2026-08-25 glm-5.2:cloud crash).
    if isinstance(tool_call.get("function"), dict):
        tool_call["function"]["name"] = _forced.expected_tool
        tool_call["function"]["arguments"] = json.dumps(tool_arguments)
    else:
        tool_call["name"] = _forced.expected_tool
        tool_call["arguments"] = json.dumps(tool_arguments)
    tool_name = _forced.expected_tool
    # The enforcer fires once per decision; clear the state
    # so a subsequent model-issued call is not re-enforced
    # and so the post-handoff hint recomputation can set a
    # fresh target if needed.
    state.forced_action = None
    # Fall through: the dispatch below now sees the
    # expected tool name and executes the routing action.
    return tool_name, tool_arguments


def _apply_lifecycle_action(
    *,
    state: _TurnState,
    mode_id: str,
    max_handoffs_per_turn: int,
    lifecycle_action: Any,
    log: logging.Logger,
) -> tuple[
    bool,
    str,
    Literal["", "paused", "stopped", "terminated"],
    str,
    YieldAction | None,
    bool,
]:
    """Apply one resolver lifecycle action and derive the loop's response.

    The resolver returns a tagged union; this is the single application point
    that replaces the ~10 scattered in-loop guards. Pause/stop/terminate and
    finish are terminal (the loop breaks before the model call; the MCP pool
    is NOT cancelled — any in-flight tool dispatch from the prior iteration
    already completed, the poll is at the top of the loop, not mid-``await``).
    A forced yield arms the pending yield and strips tools; a forced
    transition stages ``pending_planned_handoff`` and resets the per-step
    counters. Non-forced transitions (router transition_to) are handled by
    the caller's router terminal-actions block (they need the workflow
    session side effect).

    Returns ``(should_break, content, operator_exit, cap_pause_reason,
    pending_yield, strip_tools)``. The sixth element is consumed by the
    caller to advertise no tools on a stripped completion — it is a real
    output, not a discarded slot.
    """
    should_break = False
    content = ""
    operator_exit: Literal["", "paused", "stopped", "terminated"] = ""
    cap_pause_reason = ""
    pending_yield: YieldAction | None = None
    strip_tools = False

    if isinstance(lifecycle_action, _FinishAction):
        if lifecycle_action.strip_tools:
            strip_tools = True
        # If the finish is due to a handoff-loop backstop, set content
        # so the post-loop break path surfaces it.
        if "handoff" in lifecycle_action.reason:
            content = (
                f"Routing loop guard: reached {max_handoffs_per_turn} "
                f"mode handoffs in this turn without completing the chain. "
                f"Forcing a final response."
            )
        should_break = True
        return should_break, content, operator_exit, cap_pause_reason, pending_yield, strip_tools

    # ── Operator-exit actions (Phase: pause/stop/terminate) ──────────
    # Pause/stop/terminate are terminal: break before the model call.
    if isinstance(lifecycle_action, _PauseAction):
        operator_exit = "paused"
        # Distinguish cap-pause from operator-signal pause: the cap's
        # reason starts with "stuck in" (set by the stuck-in-stage cap
        # in section 5 of the resolver), while an operator signal's
        # reason is "operator pause" (section 0). Save the cap reason
        # so the post-loop code can surface a diagnostic instead of a
        # silent empty response.
        if lifecycle_action.reason != "operator pause":
            cap_pause_reason = lifecycle_action.reason
        log.info(
            "turn lifecycle: pause (mode=%s, iteration=%d, reason=%s, cap=%s)",
            mode_id,
            state.iteration,
            lifecycle_action.reason,
            bool(cap_pause_reason),
        )
        should_break = True
        return should_break, content, operator_exit, cap_pause_reason, pending_yield, strip_tools

    if isinstance(lifecycle_action, _StopAction):
        operator_exit = "stopped"
        log.info(
            "turn lifecycle: operator stop (mode=%s, iteration=%d, reason=%s)",
            mode_id,
            state.iteration,
            lifecycle_action.reason,
        )
        should_break = True
        return should_break, content, operator_exit, cap_pause_reason, pending_yield, strip_tools

    if isinstance(lifecycle_action, _TerminateAction):
        operator_exit = "terminated"
        log.info(
            "turn lifecycle: operator terminate (mode=%s, iteration=%d, reason=%s)",
            mode_id,
            state.iteration,
            lifecycle_action.reason,
        )
        should_break = True
        return should_break, content, operator_exit, cap_pause_reason, pending_yield, strip_tools

    if isinstance(lifecycle_action, YieldAction):
        pending_yield = lifecycle_action
        log.debug(
            "turn lifecycle: resolver forced yield (mode=%s, iteration=%d, target=%s)",
            mode_id,
            state.iteration,
            lifecycle_action.target_mode_id or "(in-place)",
        )
        # Strip tools on the final completion so the model produces
        # the yield question text.
        strip_tools = True
        # Fall through to the model call — the yield is applied after
        # the model produces its completion (the existing break path).

    if isinstance(lifecycle_action, _TransitionAction) and lifecycle_action.forced:
        # Forced transition (per-step budget, forced-fork/plan
        # enforcer): set ``pending_planned_handoff`` so the
        # existing synthesis block below builds the tool call.
        state.pending_planned_handoff = lifecycle_action.target_mode_id
        # Reset per-step counters for the new step.
        state.step_iteration = 0
        state.step_tool_calls = 0
        # Reset checkpoint issuance: the new step gets its own checkpoint.
        state.stage_checkpoint_step = ""
        state.stage_checkpoint_kind = ""
        log.info(
            "turn lifecycle: resolver forced transition target=%s "
            "(mode=%s, iteration=%d, reason=%s)",
            lifecycle_action.target_mode_id,
            mode_id,
            state.iteration,
            lifecycle_action.rationale,
        )
        # Clear the forced-action enforcer state so it does not
        # re-fire after the forced transition is applied.
        state.forced_action = None
        # Non-forced transitions (router transition_to) are handled
        # below in the router terminal-actions block (they need the
        # workflow session side effect).

    return should_break, content, operator_exit, cap_pause_reason, pending_yield, strip_tools


def _inject_iteration_briefing(
    *,
    state: _TurnState,
    mode_id: str,
    max_tool_iterations: int,
    per_step_max_iterations: int,
    per_step_max_tool_calls: int,
    tool_schemas: list[dict[str, Any]] | None,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    execution_policy: ExecutionPolicy | None,
    budget_exhausted: bool,
    lifecycle_action: Any,
    midpoint_nudge_text: str,
    read_loop_nudge_text: str,
    chain_advance_guidance: str,
    stalled_write_guidance: str,
    sys_segments: SystemPromptSegments,
    messages: list[dict[str, Any]],
) -> str:
    """Append actionable guidance without changing the cached conversation prefix.

    Emit the initial discrete budget and later changed guidance only at
    complete tool-batch boundaries. Updating counters must not rewrite the
    first message and invalidate every subsequent cached token. Returns the
    consumed one-shot stalled-write guidance.
    """
    _guidance_lines: list[str] = []
    if isinstance(lifecycle_action, _ContinueAction) and lifecycle_action.nudge:
        _guidance_lines.append(lifecycle_action.nudge)
    if midpoint_nudge_text:
        _guidance_lines.append(midpoint_nudge_text)
    if read_loop_nudge_text:
        _guidance_lines.append(read_loop_nudge_text)
    if chain_advance_guidance:
        _guidance_lines.append(chain_advance_guidance)
    if stalled_write_guidance:
        _guidance_lines.append(stalled_write_guidance)
        # One-shot: clear after the briefing carries it so the
        # directive cannot accumulate across iterations.
        stalled_write_guidance = ""
    guidance = tuple(_guidance_lines)
    if _kernel_settings.budget_briefing_enabled and (
        not state.lifecycle_briefed
        or (guidance and guidance != state.last_lifecycle_guidance)
        or budget_exhausted
    ):
        _briefing = _build_budget_briefing(
            state=state,
            max_tool_iterations=max_tool_iterations,
            per_step_max_iterations=per_step_max_iterations,
            per_step_max_tool_calls=per_step_max_tool_calls,
            stage_nudge_cap=_kernel_settings.stage_nudge_cap,
            tool_schemas=tool_schemas or [],
            operation_catalog=operation_catalog,
            tool_catalog=tool_catalog,
            execution_policy=execution_policy,
            budget_exhausted=budget_exhausted,
            guidance=tuple(_guidance_lines),
        )
        if _briefing:
            messages.append({"role": "user", "content": _briefing})
        state.lifecycle_briefed = True
        state.last_lifecycle_guidance = guidance
    return stalled_write_guidance


@dataclass(frozen=True, slots=True)
class _ModeHandoff:
    """The outcome of one intercepted mode handoff (Case B).

    ``action`` is the loop control: a ``_BreakIteration`` leaves the dispatch
    loop (every Case-B path does — success, loop-guard, entry/plan failure).
    """

    action: _LoopControl
    mode_id: str
    mode_config: Any
    ctx: Any
    tool_schemas: list[dict[str, Any]]
    capability_manifest: Any
    routing_hint: str
    chain_advance_guidance: str
    pending_yield: YieldAction | None
    handoff_to: str | None
    content: str


async def _intercept_mode_handoff(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    pool: MCPToolPool,
    ledger: Any,
    execution_policy: ExecutionPolicy | None,
    turn_budget: TurnBudget | None,
    routing_ctx: RoutingContext,
    preferred_model_id: str | None,
    suppress_routing_hint: bool,
    yield_policy_override: YieldPolicy | None,
    hint_override_limit: int,
    max_handoffs_per_turn: int,
    max_tool_iterations: int,
    mode_id: str,
    mode_config: Any,
    query: str,
    ctx: Any,
    messages: list[dict[str, Any]],
    capability_manifest: Any,
    routing_hint: str,
    chain_advance_guidance: str,
    pending_yield: YieldAction | None,
    handoff_to: str | None,
    content: str,
    target_stage: str,
    rationale: str,
    delegated_goal: str,
    context_payload: str,
    tool_calls: list[dict[str, Any]],
    tool_call: dict[str, Any],
    tool_name: str,
    tool_call_id: str,
    assemble_system: Callable[[str, str | None], str],
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    build_entry_ctx: Callable[..., Any],
    sys_segments: SystemPromptSegments,
    tool_schemas: list[dict[str, Any]],
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    tool_dispatch_started: float,
    log: logging.Logger,
) -> _ModeHandoff:
    """Execute one intercepted mode handoff (Case B) and its guards.

    Runs the hint-override/loop-guard tracking, delegates the mode switch to
    ``_execute_mid_turn_handoff`` (prompt swap, handoff context, surface
    rebuild, entry ops, chained-hint recompute), and surfaces the
    entry-failure / plan-failure deterministic messages. A REJECTED handoff
    (not routable, target mode missing) returns ``handoff_to`` unchanged —
    the caller's already-stamped value must survive.
    """

    # ── Case B: mode handoff (routing FSM) ────────────────
    # The forced-fork / forced-transition enforcer state
    # and per-step counters are reset by ``apply_routing``
    # below — one applier owns that bookkeeping for every
    # handoff origin (Phase 3). Override tracking and the
    # max-handoff loop guard live in
    # ``_track_handoff_and_guard_loops``.
    _loop_guard_output = _track_handoff_and_guard_loops(
        state=state,
        mode_id=mode_id,
        target_stage=target_stage,
        routing_hint=routing_hint,
        hint_override_limit=hint_override_limit,
        max_handoffs_per_turn=max_handoffs_per_turn,
        log=log,
    )
    if _loop_guard_output:
        tool_output = _loop_guard_output
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": tool_output,
            }
        )
        content = tool_output
        return _ModeHandoff(
            action=_BreakIteration(),
            mode_id=mode_id,
            mode_config=mode_config,
            ctx=ctx,
            tool_schemas=tool_schemas,
            capability_manifest=capability_manifest,
            routing_hint=routing_hint,
            chain_advance_guidance=chain_advance_guidance,
            pending_yield=pending_yield,
            handoff_to=handoff_to,
            content=content,
        )
    # Initialize the post-handoff hint to empty for every
    # handoff path. The chained-hint recomputation below
    # (inside the target-mode-found ``else`` branch)
    # overwrites this when the new mode leaves a residual
    # intent gap. Branches that reject the handoff (not
    # routable, target mode missing) leave it empty so the
    # post-tool-output nudge at the ``if post_handoff_hint``
    # check below is skipped. Without this initialization
    # those reject branches reach that check with an
    # unbound local → ``UnboundLocalError`` (logged as
    # "Tool 'transition_stage' failed in turn runner").
    # ── Case B body ────────────────────────
    # The mode-switch execution lives in
    # ``_execute_mid_turn_handoff`` (prompt swap,
    # handoff context, surface rebuild, entry ops, ctx
    # patch, mid-turn pre-turn ops, chained-hint
    # recomputation). A REJECTED handoff (not routable,
    # target mode missing) returns ``handoff_to=None``
    # and must NOT clobber the caller's already-stamped
    # ``handoff_to`` — the pre-extraction inline code
    # only assigned it on the success path.
    (
        mode_id,
        mode_config,
        ctx,
        tool_output,
        tool_schemas,
        capability_manifest,
        routing_hint,
        chain_advance_guidance,
        pending_yield,
        _helper_handoff_to,
        _,  # entry_output — the loop does not render it
    ) = await _execute_mid_turn_handoff(
        state=state,
        hooks=hooks,
        mode_id=mode_id,
        query=query,
        target_stage=target_stage,
        rationale=rationale,
        tool_call_id=tool_call_id,
        delegated_goal=delegated_goal,
        context_payload=context_payload,
        ledger=ledger,
        execution_policy=execution_policy,
        turn_budget=turn_budget,
        routing_ctx=routing_ctx,
        pool=pool,
        preferred_model_id=preferred_model_id,
        suppress_routing_hint=suppress_routing_hint,
        capability_manifest=capability_manifest,
        routing_hint=routing_hint,
        chain_advance_guidance=chain_advance_guidance,
        pending_yield=pending_yield,
        yield_policy_override=yield_policy_override,
        hint_override_limit=hint_override_limit,
        max_handoffs_per_turn=max_handoffs_per_turn,
        ctx=ctx,
        build_entry_ctx=build_entry_ctx,
        sys_segments=sys_segments,
        messages=messages,
        assemble_system=assemble_system,
        assemble_user=assemble_user,
        log=log,
        live_mode_config=mode_config,
        live_tool_schemas=tool_schemas,
    )
    # Preserve an already-stamped handoff across a
    # rejected re-handoff (self-handoff to a mode whose
    # routing targets exclude it): the inline pre-
    # extraction code never touched ``handoff_to`` on
    # the reject path, so the extraction must not
    # clobber it with the helper's None either.
    if _helper_handoff_to is not None:
        handoff_to = _helper_handoff_to
    # ``_helper_handoff_to`` is also the applied/rejected discriminator for the
    # stage event below. The helper signals a rejected handoff (target not in
    # the mode's routing targets, or an unknown target mode) only by returning
    # ``handoff_to=None``, so emitting ``ok: True`` unconditionally reported a
    # refused handoff as one that landed and named the refused target under
    # ``handoff_to``. Anything reading the stage stream then could not tell a
    # rejection from an applied switch. The sibling unknown-target branch
    # already separates itself (``ok: False``, ``transition: "unknown"``).
    _handoff_applied = _helper_handoff_to is not None
    await emit_stage(
        "tool_dispatch_complete",
        {
            "tool": tool_name,
            "tool_kind": "transition",
            "state.iteration": state.iteration,
            "tool_calls_so_far": state.total_tool_calls,
            "max_tool_calls": max_tool_iterations,
            "ok": _handoff_applied,
            "transition": "handoff" if _handoff_applied else "rejected",
            # Only an applied handoff may claim ``handoff_to``; a refused target
            # is named separately so no reader mistakes it for an achieved one.
            "handoff_to": target_stage if _handoff_applied else None,
            "rejected_target": None if _handoff_applied else target_stage,
            "max_handoffs": max_handoffs_per_turn,
            "duration_ms": int((time.monotonic() - tool_dispatch_started) * 1000),
        },
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": tool_output,
        }
    )
    # Phase 7 (one control channel): when a
    # post-handoff hint exists (the chain is not yet
    # complete), the chain-advance directive rides the
    # per-iteration lifecycle briefing
    # (``chain_advance_guidance``, set above) instead
    # of a synthesized ``user`` message — the briefing
    # is rebuilt before the next model call, so the
    # model sees the directive at the same point it
    # used to see the escalation message.
    # If the entry operation for this handoff target
    # failed, do NOT ``continue`` into the data-less
    # mode. The model would have nothing to work on and
    # would drift into an unrelated action mode. Break
    # the loop with a deterministic failure so the user
    # sees the provider failure and re-issues.
    if state.entry_failed:
        content = (
            f"The `{state.entry_failed_mode}` mode's entry "
            f"operation failed ({state.entry_failed_reason}). "
            f"Reconfigure the failed provider and re-issue the "
            f"request."
        )
        return _ModeHandoff(
            action=_BreakIteration(),
            mode_id=mode_id,
            mode_config=mode_config,
            ctx=ctx,
            tool_schemas=tool_schemas,
            capability_manifest=capability_manifest,
            routing_hint=routing_hint,
            chain_advance_guidance=chain_advance_guidance,
            pending_yield=pending_yield,
            handoff_to=handoff_to,
            content=content,
        )
    if state.plan_failed:
        # The planner (e.g. ``plan``) returned no
        # routing target. Surface a structured recovery
        # prompt instead of continuing in the data-less
        # planner mode (the 2026-07-30 bounce). The text is
        # rendered by the ONE renderer
        # (``build_plan_failure_recovery``) — the turn-start
        # origin calls it inside ``execute_entry_phase``;
        # this origin must not carry a second copy.
        content = build_plan_failure_recovery(
            mode_id=state.plan_failed_mode,
            plan_reason=state.plan_failed_reason,
            partial_step_dicts=[],
        )
        return _ModeHandoff(
            action=_BreakIteration(),
            mode_id=mode_id,
            mode_config=mode_config,
            ctx=ctx,
            tool_schemas=tool_schemas,
            capability_manifest=capability_manifest,
            routing_hint=routing_hint,
            chain_advance_guidance=chain_advance_guidance,
            pending_yield=pending_yield,
            handoff_to=handoff_to,
            content=content,
        )
    if tool_call != tool_calls[-1]:
        log.warning(
            "Model batched %d trailing tool call(s) after transition_stage. "
            "Breaking the dispatch loop to cleanly boot the new mode.",
            len(tool_calls) - tool_calls.index(tool_call) - 1,
        )
    return _ModeHandoff(
        action=_BreakIteration(),
        mode_id=mode_id,
        mode_config=mode_config,
        ctx=ctx,
        tool_schemas=tool_schemas,
        capability_manifest=capability_manifest,
        routing_hint=routing_hint,
        chain_advance_guidance=chain_advance_guidance,
        pending_yield=pending_yield,
        handoff_to=handoff_to,
        content=content,
    )


@dataclass(frozen=True, slots=True)
class _TransitionIntercept:
    """The outcome of intercepting one ``transition_stage`` tool call.

    ``action`` is the loop control the caller must apply: a
    ``_BreakIteration`` leaves the tool-calls dispatch loop, a
    ``_ContinueIteration`` skips to the next tool call. Every interception
    path resolves the call — the helper never returns a dispatch verdict.
    """

    action: _LoopControl
    mode_id: str
    mode_config: Any
    ctx: Any
    tool_schemas: list[dict[str, Any]]
    capability_manifest: Any
    routing_hint: str
    chain_advance_guidance: str
    pending_yield: YieldAction | None
    handoff_to: str | None
    transitioned_to: str | None
    content: str
    pre_handoff_text: str


async def _run_fork_transition(
    *,
    target_stage: str,
    tool_arguments: Any,
    query: str,
    state: _TurnState,
    ctx: Any,
) -> str:
    target_ids = [item.strip() for item in target_stage[5:].split(",") if item.strip()]
    if not target_ids:
        return "fork transition has no valid targets."

    catalog = get_workflow_catalog()
    invalid_target = next((item for item in target_ids if item not in catalog), "")
    if invalid_target:
        return f"fork target mode '{invalid_target}' is not in the installed catalog."

    queries = tool_arguments.get("queries")
    targets = [
        ForkTarget(
            mode_id=target_id,
            query=str(
                queries[index] if isinstance(queries, list) and index < len(queries) else query
            ),
        )
        for index, target_id in enumerate(target_ids)
    ]
    fork_result = await ctx.host.fork(ForkSpec(targets=targets))
    state.fork_results = list(fork_result.children)
    return f"Forked {len(state.fork_results)} child turns."


async def _intercept_transition_stage(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    pool: MCPToolPool,
    ledger: Any,
    execution_policy: ExecutionPolicy | None,
    turn_budget: TurnBudget | None,
    routing_ctx: RoutingContext,
    preferred_model_id: str | None,
    suppress_routing_hint: bool,
    yield_policy_override: YieldPolicy | None,
    hint_override_limit: int,
    max_handoffs_per_turn: int,
    max_tool_iterations: int,
    mode_id: str,
    mode_config: Any,
    query: str,
    ctx: Any,
    messages: list[dict[str, Any]],
    capability_manifest: Any,
    routing_hint: str,
    chain_advance_guidance: str,
    pending_yield: YieldAction | None,
    handoff_to: str | None,
    transitioned_to: str | None,
    content: str,
    pre_handoff_text: str,
    tool_calls: list[dict[str, Any]],
    tool_call: dict[str, Any],
    tool_name: str,
    tool_arguments: Any,
    tool_call_id: str,
    assemble_system: Callable[[str, str | None], str],
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    build_entry_ctx: Callable[..., Any],
    sys_segments: SystemPromptSegments,
    tool_schemas: list[dict[str, Any]],
    emit_stage: Callable[[str, dict[str, Any] | None], Awaitable[None]],
    tool_dispatch_started: float,
    log: logging.Logger,
) -> _TransitionIntercept:
    """Intercept one ``transition_stage`` call: validate, advance, or reject.

    Unified FSM routing: ``transition_stage`` takes a routable ``mode_id``
    (a mid-turn mode switch / handoff). Intra-mode workflow stages are
    retired: there is no intra-mode stage-advance target. Parallel fan-out
    is owned by the ``fork`` operation, not via transition_stage.

    A rejected handoff (not routable / target mode missing) returns
    ``handoff_to`` unchanged — the caller's already-stamped value must
    survive (the pre-extraction inline code never assigned it on the
    reject path).
    """

    def _ret(action: _LoopControl) -> _TransitionIntercept:
        return _TransitionIntercept(
            action=action,
            mode_id=mode_id,
            mode_config=mode_config,
            ctx=ctx,
            tool_schemas=tool_schemas,
            capability_manifest=capability_manifest,
            routing_hint=routing_hint,
            chain_advance_guidance=chain_advance_guidance,
            pending_yield=pending_yield,
            handoff_to=handoff_to,
            transitioned_to=transitioned_to,
            content=content,
            pre_handoff_text=pre_handoff_text,
        )

    target_stage = str(tool_arguments.get("target_stage_id") or "").strip()
    rationale = str(tool_arguments.get("rationale") or "").strip()
    delegated_goal = str(tool_arguments.get("delegated_goal") or "").strip()
    context_payload = str(tool_arguments.get("context_payload") or "").strip()
    if not target_stage:
        tool_output = "transition_stage requires target_stage_id."
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": tool_output,
            }
        )
        await emit_stage(
            "tool_dispatch_complete",
            {
                "tool": tool_name,
                "tool_kind": "transition",
                "state.iteration": state.iteration,
                "tool_calls_so_far": state.total_tool_calls,
                "ok": False,
                "transition": "invalid",
                "duration_ms": int((time.monotonic() - tool_dispatch_started) * 1000),
            },
        )
        return _ret(_ContinueIteration())
    if target_stage.startswith("fork:"):
        tool_output = await _run_fork_transition(
            target_stage=target_stage,
            tool_arguments=tool_arguments,
            query=query,
            state=state,
            ctx=ctx,
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": tool_output,
            }
        )
        return _ret(_ContinueIteration())
    # ── Guard: don't route a research/review intent into an
    # action mode after a search entry op failed this turn.
    # Once ``state.entry_failed`` is set, the research
    # backend is known dead. Letting the model hand off to
    # ``coding`` lets it author a tangible-but-wrong artifact
    # (the 2026-07-25 ``crew/`` directory) as the "answer" to
    # a research question. Reject the handoff and force the
    # model to surface the failure instead.
    if state.entry_failed and target_stage == "coding":
        tool_output = (
            "Cannot route to `coding` mode: the search/research "
            f"backend failed this turn ({state.entry_failed_mode}: "
            f"{state.entry_failed_reason}). A research/review "
            "request must not be answered by authoring artifacts. "
            "Report the search failure to the user and suggest "
            "re-issuing once the provider is reconfigured."
        )
        log.warning(
            "rejected coding handoff after entry failure (failed_mode=%s)",
            state.entry_failed_mode,
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": tool_output,
            }
        )
        return _ret(_ContinueIteration())

    # ── Unified target resolution ─────────────────────
    # Intra-mode workflow stages are retired: ``mode_config.stages`` no
    # longer exists, and ``transition_stage`` resolves a mode handoff only.
    # A stage-id target matches nothing and falls through to the routable-mode
    # guard, which rejects it as an unknown mode.
    if is_routable_mode(target_stage):
        _mh = await _intercept_mode_handoff(
            state=state,
            hooks=hooks,
            pool=pool,
            ledger=ledger,
            execution_policy=execution_policy,
            turn_budget=turn_budget,
            routing_ctx=routing_ctx,
            preferred_model_id=preferred_model_id,
            suppress_routing_hint=suppress_routing_hint,
            yield_policy_override=yield_policy_override,
            hint_override_limit=hint_override_limit,
            max_handoffs_per_turn=max_handoffs_per_turn,
            max_tool_iterations=max_tool_iterations,
            mode_id=mode_id,
            mode_config=mode_config,
            query=query,
            ctx=ctx,
            messages=messages,
            capability_manifest=capability_manifest,
            routing_hint=routing_hint,
            chain_advance_guidance=chain_advance_guidance,
            pending_yield=pending_yield,
            handoff_to=handoff_to,
            content=content,
            target_stage=target_stage,
            rationale=rationale,
            delegated_goal=delegated_goal,
            context_payload=context_payload,
            tool_calls=tool_calls,
            tool_call=tool_call,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            assemble_system=assemble_system,
            assemble_user=assemble_user,
            build_entry_ctx=build_entry_ctx,
            sys_segments=sys_segments,
            tool_schemas=tool_schemas,
            emit_stage=emit_stage,
            tool_dispatch_started=tool_dispatch_started,
            log=log,
        )
        mode_id = _mh.mode_id
        mode_config = _mh.mode_config
        ctx = _mh.ctx
        tool_schemas = _mh.tool_schemas
        capability_manifest = _mh.capability_manifest
        routing_hint = _mh.routing_hint
        chain_advance_guidance = _mh.chain_advance_guidance
        if _mh.pending_yield is not None:
            pending_yield = _mh.pending_yield
        if _mh.handoff_to is not None:
            handoff_to = _mh.handoff_to
        content = _mh.content
        return _ret(_mh.action)

    tool_output = (
        f"Unknown transition target: '{target_stage}'. "
        f"It is not a stage in mode '{mode_id}' or a routable mode."
    )
    await emit_stage(
        "tool_dispatch_complete",
        {
            "tool": tool_name,
            "tool_kind": "transition",
            "state.iteration": state.iteration,
            "tool_calls_so_far": state.total_tool_calls,
            "ok": False,
            "transition": "unknown",
            "transitioned_to": transitioned_to,
            "duration_ms": int((time.monotonic() - tool_dispatch_started) * 1000),
        },
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": tool_output,
        }
    )
    return _ret(_ContinueIteration())


async def _dispatch_capability_and_track(
    *,
    tool_name: str,
    tool_arguments: Any,
    tool_kind: str,
    ctx: Any,
    state: _TurnState,
    ledger: Any,
    pool: MCPToolPool,
    operation_catalog: Any,
    tool_catalog: Any,
    exec_op: Any,
    hooks: TurnHooks,
    recovery_item_id: str | None,
    recovery_retry_policy: str,
    build_recovery_identity_fn: Any,
    messages: list[dict[str, Any]],
    tool_call_id: str,
    mode_id: str,
    emit_stage: Any,
    log: logging.Logger,
) -> dict[str, Any]:
    """Dispatch one capability call and track its result on the turn state.

    Returns ``{"tool_output": str, "delegate_yield": YieldAction | None}``.
    A delegate child's model-yield propagates to the user: the caller
    stamps the pending yield, marks the turn yielded, and breaks the
    dispatch loop (the messages append happens here so the in-turn
    history records the tool's yield receipt).
    """
    dispatch_id = mint_dispatch_id()
    _outcome = await dispatch_capability(
        tool_name=tool_name,
        tool_arguments=tool_arguments if isinstance(tool_arguments, dict) else {},
        tool_kind=tool_kind,
        ctx=ctx,
        state=state,
        ledger=ledger,
        pool=pool,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
        exec_op=exec_op,
        hooks=hooks,
        recovery_item_id=recovery_item_id,
        recovery_retry_policy=recovery_retry_policy,
        build_recovery_identity_fn=build_recovery_identity_fn,
        # Dispatch-level join keys (Evidence Envelope §2). ``dispatch_id`` is
        # minted here so every dispatch -- including one that raises
        # ApprovalRequired and never runs -- has an identity, which is what
        # lets its telemetry row and approval row address its transcript tool
        # result. ``tool_call_id`` is the provider's id, the id the transcript
        # result carries; ``call_id`` names the model call that asked for it.
        dispatch_id=dispatch_id,
        tool_call_id=tool_call_id,
        call_id=state.current_call_id,
        iteration=state.iteration,
        log=log,
    )
    tool_output = _outcome.tool_output

    result_summary = summarize_json_result(tool_output)
    await emit_stage(
        "tool_dispatch_complete",
        {
            "tool": tool_name,
            "tool_kind": tool_kind,
            "_state.iteration": state.iteration,
            "tool_calls_so_far": state.total_tool_calls,
            "ok": _outcome.is_ok,
            "duration_ms": _outcome.duration_ms,
            "result_preview": result_summary[:200],
            "result_chars": len(tool_output),
        },
    )

    if not tool_output.strip():
        tool_output = "Done"

    # Track the latest tool result for the model router.
    state.last_tool_result_text = str(tool_output)
    state.last_operation_result = _outcome.operation_result
    state.tool_results_received += 1

    delegate_yield = _outcome.delegate_yield
    if delegate_yield is not None:
        log.info(
            "delegate child model_yield propagated to user (mode=%s, iteration=%d)",
            mode_id,
            state.iteration,
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": f"Yielded to user: {delegate_yield.question}",
            }
        )

    return {
        "tool_output": tool_output,
        "delegate_yield": delegate_yield,
        "tool_result": _outcome.tool_result,
    }


def _wire_build_entry_ctx(
    *,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    resolve_model: Callable[[str], Any],
    complete: Callable[..., Awaitable[Any]],
    exec_op: Any,
    mcp_tool_executor: Any,
    delegate_fn: Any,
    fork_fn: Any,
    tool_output_bus: Any,
) -> Callable[..., Any]:
    """Build the ``build_entry_ctx(**overrides)`` factory for entry operations.

    Binds the mode/identity/service seams plus the turn-scoped executor,
    delegate, fork, and tool-output-bus closures; overrides patch the
    per-call-site kwargs (e.g. the conversation excerpt on the early
    user-context pass).
    """

    def _build_entry_ctx(**overrides: Any) -> Any:
        base_ctx_kwargs: dict[str, Any] = {
            "mode_id": mode_id,
            "query": query,
            "resolve_model_fn": resolve_model,
            "complete_fn": complete,
            "read_authored_text_fn": getattr(
                hooks.context_seams.content_registry,
                "read_authored_text",
                None,
            ),
            "execute_tool_fn": mcp_tool_executor,
            "execute_operation_fn": exec_op,
            "state_provider": hooks.services.state_provider,
            "capability_binding_provider": hooks.services.capability_binding_provider,
            "approval_service": hooks.services.approval_service,
            "code_change_artifact_store": hooks.services.code_change_artifact_store,
            "sandbox_runner": getattr(hooks.services, "sandbox_runner", None),
            "gateway_provider_fn": lambda: hooks.context_seams.provider_gateways,
            "workspace_id": hooks.identity.workspace_id,
            "user_id": hooks.identity.user_id,
            "user_slug": hooks.identity.user_slug,
            "user_name": hooks.identity.user_name,
            "principal_key": hooks.identity.principal_key,
            "thread_store_slug": hooks.identity.thread_store_slug,
            "conversation_id": hooks.identity.conversation_id,
            "surface_type": hooks.identity.surface_type,
            "surface_id": hooks.identity.surface_id,
            "memory_scope": hooks.identity.memory_scope,
            "task_id": hooks.identity.task_id,
            "session_plan_digest": hooks.identity.session_plan_digest,
            "data_dir": hooks.services.data_dir,
            "thread_dir": hooks.services.thread_dir,
            "turn_index": hooks.identity.turn_index,
            "delegate_fn": delegate_fn,
            "fork_fn": fork_fn,
            "model_router": hooks.context_seams.model_router,
            "event_bus": tool_output_bus,
            "request_recorder": hooks.models.record_request,
            "response_recorder": hooks.models.record_response,
        }
        base_ctx_kwargs.update(overrides)
        # Execution identity and lineage (Evidence Envelope §4). The dispatch
        # context inherits them from the turn's own identity, so every row a
        # tool or operation dispatch publishes names its execution and, for a
        # child turn, the turn and spawn dispatch it descends from.
        return _build_minimal_context(**base_ctx_kwargs).model_copy(
            update={
                "turn_id": hooks.identity.turn_id,
                "parent_turn_id": hooks.identity.parent_turn_id,
                "parent_dispatch_id": hooks.identity.parent_dispatch_id,
            }
        )

    return _build_entry_ctx


def _apply_router_terminal_action(
    *,
    state: _TurnState,
    router_decision: Any,
    effective_tools: Any,
    transitioned_to: str | None,
    log: logging.Logger,
) -> tuple[Any, str | None]:
    """Apply a terminal router decision (``finish`` / ``transition_to``).

    Both reuse the existing budget-finalization path: tools are stripped
    (``effective_tools = None``) so the model must respond with text.
    ``transition_to`` first records the target stage on ``transitioned_to``
    (the TurnResult and thread carry it; the WorkflowView derives the
    stage from it on the next turn — no mutable position is updated here).
    """
    if router_decision is None:
        return effective_tools, transitioned_to
    if router_decision.finish.strip():
        log.debug(
            "router finish action (iteration=%d, reason=%s); forcing final",
            state.iteration,
            router_decision.finish,
        )
        return None, transitioned_to
    if router_decision.transition_to.strip():
        target_stage = router_decision.transition_to.strip()
        log.debug(
            "router transition_to action (iteration=%d, stage=%s); forcing final summary",
            state.iteration,
            target_stage,
        )
        return None, target_stage
    return effective_tools, transitioned_to


async def _apply_output_guard(
    *,
    hooks: TurnHooks,
    mode_id: str,
    content: str,
    turn_blocked: bool,
    block_origin: str,
    log: logging.Logger,
) -> tuple[str, bool, str]:
    """Run the output guard and apply its sanitization/block decision.

    Runs before on_complete/store_mem so the persisted and delivered text
    is the sanitized/safe-fallback version. Blocked outputs emit a
    guardrail.audit event; a publish failure is logged and swallowed
    (audit is observational, never turn-fatal).
    """
    guard_surface = _turn_guard_surface(hooks)
    output_guard_result = await hooks.context_seams.output_guard.validate(content, guard_surface)
    if not turn_blocked:
        if not output_guard_result.allowed:
            original_len = len(content)
            safe_fallback = "I'm unable to provide that response. Please rephrase your request."
            log.warning(
                "Output guard blocked turn for mode=%s (original_len=%d)",
                mode_id,
                original_len,
            )
            try:
                await hooks.context_seams.event_bus.publish(
                    "guardrail.audit",
                    {
                        "surface_id": guard_surface.surface_id,
                        "mode_id": mode_id,
                        "blocked_reason": output_guard_result.blocked_reason or "",
                        "original_text_len": original_len,
                    },
                )
            except Exception as audit_exc:  # pylint: disable=broad-except
                log.warning("guardrail.audit publish failed: %s", audit_exc)
            return safe_fallback, True, "output_guard"
        if output_guard_result.sanitized_text is not None:
            content = output_guard_result.sanitized_text
    return content, turn_blocked, block_origin


class _TurnEntryOutcome(NamedTuple):
    """The ordered result of the Phase-1 turn-start sequence.

    Positional order is load-bearing: callers unpack it positionally.
    """

    early_return: TurnResult | None
    query: str
    suppress_routing_hint: bool
    early_user_context: str
    pre_briefing: str
    system_prompt: str
    slice_outcomes: list[SliceOutcome]
    mode_instruction: str
    stage_instruction: str | None
    ctx: Any
    #: Optional factored stable base ``(invariant, mode_tail)`` from
    #: ``assemble_system_prompt_parts``. ``None`` means the merged-base
    #: path seeded the registry via ``from_base``.
    system_prompt_parts: tuple[str, str] | None = None


async def _run_turn_entry_sequence(
    *,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    mode_config: Any,
    stage_id_override: str | None,
    ledger: CallLedger,
    execution_policy: ExecutionPolicy | None,
    routing_ctx: RoutingContext,
    preferred_model_id: str | None,
    caller_suppress_routing_hint: bool,
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    assemble_system: Callable[[str, str | None], str],
    build_entry_ctx: Callable[..., Any],
    plan_steps_to_workflow_steps_fn: Any,
    promises_routing_contract_fn: Any,
    resume_in_flight_target_fn: Any,
    run_mode_entry_operations_fn: Any,
    state: _TurnState,
    log: logging.Logger,
    continuation: TurnContinuation | None = None,
) -> _TurnEntryOutcome:
    """Run the Phase-1 sequence: entry phase, pre-turn ops, input guard, slice.

    Returns ``(early_return, query, suppress_routing_hint, early_user_context,
    pre_briefing, system_prompt, slice_outcomes, mode_instruction,
    stage_instruction)``. ``early_return`` is non-None only when the entry
    phase or the input guard ended the turn; the caller returns it verbatim.

    ``caller_suppress_routing_hint`` is the ``run_turn`` caller's flag
    (``True`` for delegate/fork children). Suppression is sticky: the entry
    phase's own flag (set when the planner or the resume-in-flight gate is
    driving the handoff) can only ADD suppression, never lift the caller's.
    Without the OR, a delegate child in a no-entry-op chat mode had its
    suppression downgraded to ``False`` and re-ran the full routing pipeline
    against the parent's multi-intent query — re-escalating to the planner
    and blowing the delegate's ``timeout_seconds`` (the 2026-10-06 13:25
    UTC incident).
    """
    if continuation is not None:
        context = OperationExecutionContext.model_validate_json(continuation.context_json)
        ctx = build_entry_ctx()
        # The persisted context wins for everything it carried, except the
        # thread store stem: that names where this turn's evidence lives, and
        # it is the live host's answer, not the saved one's. A continuation
        # saved before the stem existed carries none, so adopting it would
        # make this turn write rows no scoped read could find.
        stem = ctx.thread_store_slug
        ctx = ctx.model_copy(update=context.model_dump())
        ctx.thread_store_slug = stem
        ctx.approval_request_id = continuation.approval_request_id
        return _TurnEntryOutcome(
            None,
            query,
            caller_suppress_routing_hint,
            "",
            "",
            str((state.messages[0] if state.messages else {}).get("content", "")),
            [],
            continuation.mode_instruction,
            None,
            ctx,
        )
    entry_result = await execute_entry_phase(
        mode_id=mode_id,
        query=query,
        mode_config=mode_config,
        hooks=hooks,
        ledger=ledger,
        execution_policy=execution_policy,
        routing_ctx=routing_ctx,
        preferred_model_id=preferred_model_id,
        assemble_user_fn=assemble_user,
        build_minimal_context_fn=build_entry_ctx,
        plan_steps_to_workflow_steps_fn=plan_steps_to_workflow_steps_fn,
        promises_routing_contract_fn=promises_routing_contract_fn,
        resume_in_flight_target_fn=resume_in_flight_target_fn,
        run_mode_entry_operations_fn=run_mode_entry_operations_fn,
    )
    if entry_result.early_return is not None:
        return _TurnEntryOutcome(
            entry_result.early_return,
            query,
            caller_suppress_routing_hint,
            "",
            "",
            "",
            [],
            "",
            None,
            None,
        )

    if entry_result.pending_planned_handoff:
        state.pending_planned_handoff = entry_result.pending_planned_handoff
    # One plan recorder for both entry origins (F1): the turn-start path
    # previously staged the prefix and seeded the host position inline —
    # a second implementation of the same concern that drifted into the
    # discarded-plan incident. See ``_record_turn_plan_position``.
    _record_turn_plan_position(
        state=state,
        hooks=hooks,
        target_stage=mode_id,
        entry_result=entry_result,
        origin="turn_start",
        log=log,
    )
    # Sticky suppression: the entry phase may add its own suppression
    # (planner / resume-in-flight paths), but only the caller's flag can
    # lift it — delegate/fork children must never be downgraded to False.
    suppress_routing_hint = caller_suppress_routing_hint or bool(entry_result.suppress_routing_hint)
    query = entry_result.first_step_query or query
    early_user_context = entry_result.early_user_context

    # Chat/workflow modes: run pre-turn operations through the one
    # pre-turn operations runner (the handoff origin calls the same
    # runner through ``_run_handoff_pre_turn_operations``).
    ctx = build_entry_ctx(conversation_excerpt_markdown=early_user_context)
    pre_result = await _run_mode_pre_turn_operations(
        mode_id=mode_id,
        build_entry_ctx=build_entry_ctx,
        ledger=ledger,
        execution_policy=execution_policy,
        log=log,
    )
    pre_briefing = _extract_pre_turn_briefing(pre_result)
    # ── Phase 1.0: Input guard ─────────────────────────────────────
    # Runs before the pre-turn slice so a blocked input does not consume
    # house-keeping budget. A sanitizing guard rewrites the query for the
    # remainder of the turn.
    input_guard_result = await _validate_turn_input(hooks, query)
    if not input_guard_result.allowed:
        blocked_reason = input_guard_result.blocked_reason or "Input blocked by safety policy."
        log.warning("Input guard blocked turn for mode=%s: %s", mode_id, blocked_reason)
        return _TurnEntryOutcome(
            TurnResult(
                response_text=blocked_reason,
                blocked=True,
                block_origin="input_guard",
            ),
            query,
            suppress_routing_hint,
            early_user_context,
            pre_briefing,
            "",
            [],
            "",
            None,
            None,
        )
    if input_guard_result.sanitized_text is not None:
        query = input_guard_result.sanitized_text

    # ── Phase 1.5: Pre-turn opportunistic slice ────────────────────────
    # Fires before the model call so any state the recall/assemble
    # hooks will read is fresh. Bounded by the pressure curve. The slice
    # fire and the mode/stage instruction resolution live in
    # ``_pre_turn_slice_and_instructions`` (Phase 6c: uniform instruction
    # injection — the mode intro is the mode body, the current stage's
    # body injects when the stage carries one).
    slice_outcomes, mode_instruction, stage_instruction, _ = await _pre_turn_slice_and_instructions(
        hooks=hooks,
        mode_id=mode_id,
        query=query,
        mode_config=mode_config,
        stage_id_override=stage_id_override,
    )
    system_prompt = assemble_system(mode_instruction, stage_instruction)
    _system_prompt_parts: tuple[str, str] | None = None
    _parts_hook = hooks.context.assemble_system_prompt_parts
    if _parts_hook is not None:
        _invariant, _mode_tail = _parts_hook(mode_instruction, stage_instruction)
        _system_prompt_parts = (_invariant, _mode_tail)
        system_prompt = "\n\n".join(part for part in (_invariant, _mode_tail) if part.strip())
    return _TurnEntryOutcome(
        None,
        query,
        suppress_routing_hint,
        early_user_context,
        pre_briefing,
        system_prompt,
        slice_outcomes,
        mode_instruction,
        stage_instruction,
        ctx,
        _system_prompt_parts,
    )


def _bounded_aborted_completion_content(
    *,
    content: str,
    finish_reason: str,
    mode_id: str,
    iteration: int,
    log: logging.Logger,
) -> str:
    """Render the user-facing diagnostic for an aborted empty completion."""
    if finish_reason == "repetition":
        excerpt_limit = int(
            getattr(
                _kernel_settings,
                "stream_repetition_excerpt_chars",
                800,
            )
            or 0
        )
        sample = content.splitlines()[-1]
        if excerpt_limit <= 0:
            sample = ""
        elif len(sample) > excerpt_limit:
            sample = sample[: excerpt_limit - 1] + "…"
        log.warning(
            "stream repetition circuit-breaker stopped a completion "
            "(mode=%s iteration=%d); ending the turn without a retry",
            mode_id,
            iteration,
        )
        message = (
            "The model entered a repetitive-output loop, so Lisa stopped "
            "the stream before it consumed the remaining completion "
            "budget. The full partial completion remains in the "
            "model-call archive."
        )
        if sample:
            message += f"\n\nSample line:\n\n{sample}"
        return message
    log.warning(
        "completion truncated at the token cap with no tool calls "
        "(mode=%s iteration=%d); ending the turn instead of synthesizing "
        "a dispatch the model never emitted",
        mode_id,
        iteration,
    )
    return (
        "The model reached its token cap before emitting a tool call, so "
        f"nothing was dispatched. Its partial response follows.\n\n{content}"
    )


async def _process_empty_completion(  # noqa: C901, PLR0911  # linear guard chain: one ordered break/continue per incident fix
    *,
    hooks: TurnHooks,
    state: _TurnState,
    mode_id: str,
    query: str,
    completion: Any,
    assistant_msg: dict[str, Any],
    pre_handoff_text: str,
    pending_yield: Any,
    content: str,
    content_source: str,
    turn_reasoning_text: str,
    stalled_write_guidance: str,
    budget_forces_final: Callable[[], bool],
    yield_policy_override: YieldPolicy | None,
    mode_config: Any,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    turns_in_stage: int,
    max_tool_iterations: int,
    log: logging.Logger,
) -> tuple[
    list[dict[str, Any]],
    bool,
    str,
    str,
    str,
    str,
    bool,
    str,
    _LoopControl,
]:
    """Handle a model completion with no tool calls (the empty-completion path).

    Runs the forced-action enforcer / do-the-work backstop synthesis, applies
    a pending forced yield, arms the write-contract backstop and the
    stalled-write rescue, and returns the updated loop values plus a control
    action: a ``_DispatchToolBatch`` (continue to dispatch the synthesized
    calls), a ``_BreakIteration`` (end the turn with ``content``), or a
    ``_ContinueIteration`` (next while-iteration).
    """
    synthesized_forced = False
    tool_calls, synthesized_forced, pre_handoff_text = _synthesize_empty_completion_call(
        hooks=hooks,
        state=state,
        mode_id=mode_id,
        query=query,
        completion=completion,
        assistant_msg=assistant_msg,
        pre_handoff_text=pre_handoff_text,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
        log=log,
    )

    # Use the tail-quote extractor at this user-facing site so a
    # reasoning model that burned its budget on thinking surfaces a
    # short labeled quote of the tail of its reasoning instead of a
    # wall of raw thought presented as the answer (the 2026-09-18
    # rambling relapse). ``completion_content`` stays the canonical
    # fold for parsers and the in-turn history recording above —
    # only what is surfaced to the user is bounded here.
    _visible_text, _tail_caveat = reasoning_tail_excerpt(completion)
    content = _visible_text or _tail_caveat
    if _tail_caveat:
        content_source = REASONING_TAIL_CONTENT_SOURCE
        # Keep the FULL reasoning for the thread entry (exhaustive
        # at rest); the caveat quotes only its tail.
        turn_reasoning_text = str(
            getattr(completion, "reasoning_content", "")
            or getattr(completion, "reasoning", "")
            or ""
        )

    if not synthesized_forced:
        # ── Narrated-tool-call salvage (the 2026-12-06 turns 1435-1438
        # regression) ────────────────────────────────────────────────
        # The completion carries no visible content and no tool calls,
        # but its reasoning narrates a complete tool call in the
        # provider's angle-tag markup naming a tool actually offered
        # this turn — the call exists, it was just emitted on the wrong
        # channel and never dispatched. Ending the turn here surfaces
        # the reasoning-tail caveat as the response while the model's
        # intended work sits unexecuted (four consecutive turns ended
        # this way on "finish up."). One corrective directive per turn:
        # the next iteration's briefing tells the model to re-issue the
        # call on the tool_calls channel, and the loop continues. A
        # second narrated-only completion falls through to the honest
        # natural-completion ending.
        _narrated_guidance = _narrated_tool_call_rescue_guidance(
            state=state,
            completion=completion,
            pending_yield=pending_yield,
            mode_id=mode_id,
            log=log,
        )
        if _narrated_guidance:
            # The caveat computed above is provisional, not the turn's
            # outcome: the loop continues, and a later iteration's
            # completion owns the final content. Reset the tail-marker
            # pair so a later visible answer does not inherit the
            # narrated iteration's ``reasoning_tail`` provenance (the
            # marker is content-borne, and this iteration produced
            # content only by the caveat path).
            content = ""
            content_source = ""
            turn_reasoning_text = ""
            return (
                tool_calls,
                synthesized_forced,
                pre_handoff_text,
                content,
                content_source,
                turn_reasoning_text,
                False,
                _narrated_guidance,
                _ContinueIteration(),
            )

        # ── Unified turn lifecycle: apply pending yield ──────────
        # A forced yield (stuck-in-stage cap, iteration cap, or
        # recovery stall) was set earlier in this iteration. The
        # model produced no tool calls (it either complied with the
        # stripped-tools force-final path, or it finished naturally
        # at the same iteration the cap fired). Instead of accepting
        # the model's text as the final answer, break the loop with
        # the yield's question as the turn content so the user can
        # redirect. The thread entry records
        # ``yielded=True`` on the thread entry.
        #
        # The hallucinated-transition guard, chain-incomplete guard,
        # and write-tool guard that lived here were removed in the
        # unified-lifecycle cutover. They injected ``user`` messages
        # to correct models that narrated transitions instead of
        # calling ``transition_stage``, or stopped silently with a
        # routing hint active. The unified lifecycle replaces that
        # "beg via nudges" pattern: the harness either forces a
        # ``TransitionAction`` (the forced-fork/plan enforcers
        # below, which are kernel-takes-over, not nudge-and-beg) or
        # forces a ``YieldAction`` (the cap paths). The model's
        # narrated transition is now accepted as a final response —
        # if the workflow is incomplete, the user can reply and the
        # routing hint will re-fire on the next turn.
        if pending_yield is not None:
            content = pending_yield.question
            log.debug(
                "turn lifecycle: applying forced yield (mode=%s, iteration=%d, target=%s)",
                mode_id,
                state.iteration,
                pending_yield.target_mode_id or "(in-place)",
            )
            return (
                tool_calls,
                synthesized_forced,
                pre_handoff_text,
                content,
                content_source,
                turn_reasoning_text,
                True,
                stalled_write_guidance,
                _BreakIteration(),
            )

        if state.unfillable_work_tool and not state.write_backstop_reminded:
            state.write_backstop_reminded = True
            stalled_write_guidance = (
                f"Call {state.unfillable_work_tool} with complete arguments to do the requested "
                "work, or ask the user for missing details. Do not claim a write without a result."
            )
            return (
                tool_calls,
                synthesized_forced,
                pre_handoff_text,
                content,
                content_source,
                turn_reasoning_text,
                False,
                stalled_write_guidance,
                _ContinueIteration(),
            )
        if state.unfillable_work_tool and state.total_tool_calls == 0:
            state.routing_misfire_prose = _synthesized_call_missing_all_required(
                state.unfillable_work_tool,
                {},
                operation_catalog=operation_catalog,
                tool_catalog=tool_catalog,
            )

        # ── Truncated-completion abort ────────────────────────────
        # The model produced prose but stopped at the token cap without
        # emitting a tool call, and the rescue above already retried at a
        # doubled budget. Arming the backstop here synthesizes an
        # argument-less dispatch that can only fail, fail the approval, and
        # re-enter the loop (2026-09-30: four retry cycles, 220k-token
        # prompts, zero bytes written). Name the real cause instead. An
        # empty truncated completion still falls through to the yield.
        finish_reason = getattr(completion, "finish_reason", None)
        if content and not tool_calls and finish_reason in {"length", "repetition"}:
            # Only a token-cap truncation is resumable. A repetition stop is
            # the runaway-output guard deliberately ending the turn; resuming
            # it would re-run the loop the guard stopped, and the documented
            # contract keeps its terminal bounded-sample response.
            _pause_policy = _resolve_yield_policy(mode_config, yield_policy_override)
            pause_after_truncation = finish_reason == "length" and (
                _pause_policy.allowed or _pause_policy.fallback_mode
            )
            if pause_after_truncation:
                state.token_cap_hit = True
            content = _bounded_aborted_completion_content(
                content=content,
                finish_reason=finish_reason,
                mode_id=mode_id,
                iteration=state.iteration,
                log=log,
            )
            if pause_after_truncation:
                return (
                    tool_calls,
                    synthesized_forced,
                    pre_handoff_text,
                    content,
                    content_source,
                    turn_reasoning_text,
                    False,
                    stalled_write_guidance,
                    _ContinueIteration(),
                )
            return (
                tool_calls,
                synthesized_forced,
                pre_handoff_text,
                content,
                content_source,
                turn_reasoning_text,
                False,
                stalled_write_guidance,
                _BreakIteration(),
            )

        # ── Write-contract empty-completion backstop ──────────────
        # Live in ``_arm_write_contract_backstop`` (gated narrowly
        # to avoid masking genuine hallucination; arms the one-shot
        # ``forced_work_tool`` synthesizer).
        if _arm_write_contract_backstop(
            state=state,
            mode_id=mode_id,
            mode_config=mode_config,
            budget_forces_final=budget_forces_final,
            log=log,
        ):
            return (
                tool_calls,
                synthesized_forced,
                pre_handoff_text,
                content,
                content_source,
                turn_reasoning_text,
                False,
                stalled_write_guidance,
                _ContinueIteration(),
            )

        # ── Stalled-write rescue (read-work, no write attempt) ────
        # Live in ``_arm_stalled_write_rescue`` (one-shot Phase-7
        # guidance line riding the next iteration's briefing).
        stalled_write_guidance = _arm_stalled_write_rescue(
            state=state,
            mode_id=mode_id,
            mode_config=mode_config,
            content=content,
            turns_in_stage=turns_in_stage,
            log=log,
        )
        if stalled_write_guidance:
            return (
                tool_calls,
                synthesized_forced,
                pre_handoff_text,
                content,
                content_source,
                turn_reasoning_text,
                False,
                stalled_write_guidance,
                _ContinueIteration(),
            )

        log.debug(
            "turn loop: natural completion (mode=%s, iteration=%d, "
            "no tool calls, no pending yield)",
            mode_id,
            state.iteration,
        )
        if not content:
            # Natural completion with zero tool calls AND empty
            # content: the provider produced nothing usable. This
            # break path bypasses the ``if not tools_dispatched``
            # warning further down (that block only runs when
            # tool_calls existed but none dispatched), so without
            # this diagnostic the post-loop fallback yields the
            # "empty response" question with NO logged cause. The
            # 2026-09-02 incident: glm-5.3-flash:cloud via Ollama
            # burned the whole completion budget on reasoning the
            # gateway did not extract, produced ``content=""``, and
            # every such turn exited silently here.
            # ``finish_reason`` distinguishes truncation
            # (``length``) from a clean-but-empty stop.
            log.warning(
                "turn loop: natural completion returned empty content "
                "(mode=%s, iteration=%d/%d, finish_reason=%s, "
                "completion_tokens=%d, reasoning_tokens=%d) — "
                "harness will yield for redirect; if "
                "finish_reason=length, reasoning consumed the "
                "completion budget before any visible text",
                mode_id,
                state.iteration,
                max_tool_iterations,
                getattr(completion, "finish_reason", "unknown"),
                state.total_completion_tokens,
                state.total_reasoning_tokens,
            )
    # A synthesized forced call falls through to the dispatch loop below
    # (a dispatch verdict); a natural completion ends the turn (a break).
    action: _LoopControl = _DispatchToolBatch() if synthesized_forced else _BreakIteration()
    return (
        tool_calls,
        synthesized_forced,
        pre_handoff_text,
        content,
        content_source,
        turn_reasoning_text,
        False,
        stalled_write_guidance,
        action,
    )


class _TurnInfrastructure:
    """Turn-scoped infrastructure assembled once before the tool loop.

    Carries the delegate/fork/delegate closures, the call ledger, the
    seeded ``_TurnState``, the guard caps, the routing context, and the
    stage/tool-output emitters so the turn loop body stays flat.
    """

    __slots__ = (
        "budget_forces_final_fn",
        "delegate_fn",
        "emit_stage",
        "emit_stage_fn",
        "emit_tool_output",
        "emit_tool_output_fn",
        "fork_fn",
        "hint_override_limit",
        "ledger",
        "max_handoffs_per_turn",
        "mcp_tool_executor",
        "mcp_tool_executor_fn",
        "on_stage_hook",
        "record_model_usage_fn",
        "resolve_iteration_model_fn",
        "routing_ctx",
        "state",
        "tool_output_bus",
        "turn_start_mono",
        "yield_policy_override",
    )

    def __init__(
        self,
        *,
        delegate_fn: Any,
        ledger: CallLedger,
        turn_start_mono: float,
        state: _TurnState,
        on_stage_hook: Any,
        max_handoffs_per_turn: int,
        hint_override_limit: int,
        yield_policy_override: YieldPolicy | None,
        routing_ctx: RoutingContext,
        emit_stage: Any,
        tool_output_bus: Any,
        emit_tool_output: Any,
        fork_fn: Any,
        mcp_tool_executor: Any,
        resolve_iteration_model_fn: Any,
        record_model_usage_fn: Any,
        budget_forces_final_fn: Any,
        emit_stage_fn: Any,
        emit_tool_output_fn: Any,
        mcp_tool_executor_fn: Any,
    ) -> None:
        self.delegate_fn = delegate_fn
        self.ledger = ledger
        self.turn_start_mono = turn_start_mono
        self.state = state
        self.on_stage_hook = on_stage_hook
        self.max_handoffs_per_turn = max_handoffs_per_turn
        self.hint_override_limit = hint_override_limit
        self.yield_policy_override = yield_policy_override
        self.routing_ctx = routing_ctx
        self.emit_stage = emit_stage
        self.tool_output_bus = tool_output_bus
        self.emit_tool_output = emit_tool_output
        self.fork_fn = fork_fn
        self.mcp_tool_executor = mcp_tool_executor
        self.resolve_iteration_model_fn = resolve_iteration_model_fn
        self.record_model_usage_fn = record_model_usage_fn
        self.budget_forces_final_fn = budget_forces_final_fn
        self.emit_stage_fn = emit_stage_fn
        self.emit_tool_output_fn = emit_tool_output_fn
        self.mcp_tool_executor_fn = mcp_tool_executor_fn


def _prepare_turn_infrastructure(
    *,
    hooks: TurnHooks,
    pool: MCPToolPool,
    mode_id: str,
    query: str,
    resolve_model: Callable[[str], Any],
    complete: Callable[..., Awaitable[Any]],
    exec_op: Any,
    turn_budget: TurnBudget | None,
    execution_policy: ExecutionPolicy | None,
    max_tool_iterations: int,
    logger_override: logging.Logger | None,
    log: logging.Logger,
    sub_turn_kind: str | None,
    delegate_depth: int,
    yield_policy_override: YieldPolicy | None,
    state_capture: list[Any] | None = None,
    continuation: TurnContinuation | None = None,
) -> _TurnInfrastructure:
    """Assemble the turn-scoped infrastructure before the tool loop.

    Builds the delegate/fork closures, the call ledger, the seeded
    ``_TurnState`` (budget caps, sub-turn kind, action-tool contract), the
    guard caps, the routing context, and the stage/tool-output emitters.
    """
    # Wall-clock anchor shared by this turn's delegate closures. Nested
    # delegates use it to receive the remaining parent wall budget rather
    # than re-arming the full operation timeout.
    turn_start_mono = time.monotonic()

    # ── Delegate hook wiring ──────────────────────────────────────────
    # Build the ``delegate_fn`` closure that the pack-level ``delegate``
    # operation calls via ``ctx.host.delegate(spec)``. The closure captures
    # the turn's hooks, budget, execution policy, and the current depth so
    # the delegate child runs as a ``sub_turn_kind="delegate"`` turn at
    # ``depth + 1``. See ``_wire_delegate_fn``.
    delegate_fn = _wire_delegate_fn(
        hooks=hooks,
        delegate_depth=delegate_depth,
        turn_budget=turn_budget,
        execution_policy=execution_policy,
        turn_start_mono=turn_start_mono,
        logger_override=logger_override,
    )

    # Per-turn call ledger shared across all dispatch branches (operations,
    # pack tools, MCP tools). Enforces ``max_calls_per_turn`` uniformly; the
    # declarative operation runtime keeps its own in-loop counter for its
    # bounded sub-agent, but the ledger is the authoritative cross-branch cap.
    ledger = CallLedger()
    # ── Mutable turn state (extracted to _TurnState) ───────────────────
    # Promoted from nested closures to a dataclass + module-level functions
    # in kernel.turn_phases._turn_state.  The state object is threaded
    # through every helper call instead of being captured by closures.
    from kernel.turn_phases._turn_state import (
        budget_forces_final as budget_forces_final_fn,
    )
    from kernel.turn_phases._turn_state import emit_stage as emit_stage_fn
    from kernel.turn_phases._turn_state import (
        emit_tool_output as emit_tool_output_fn,
    )
    from kernel.turn_phases._turn_state import (
        mcp_tool_executor as mcp_tool_executor_fn,
    )
    from kernel.turn_phases._turn_state import (
        record_model_usage as record_model_usage_fn,
    )
    from kernel.turn_phases._turn_state import (
        resolve_iteration_model as resolve_iteration_model_fn,
    )

    state = continuation.restore_state() if continuation is not None else _TurnState()
    if state.dispatch_scope_token == "":
        # One opaque token per turn, and a distinct one per fork/delegate
        # child, so a host can key per-turn dispatch bookkeeping without
        # inspecting message contents. A resumed turn keeps the token it
        # started with (the continuation restores the state).
        state.dispatch_scope_token = uuid4().hex
    if continuation is None:
        state.auto_approval_limit = _kernel_settings.max_auto_approved_actions
    if continuation is not None:
        ledger.counts = dict(state.call_ledger_counts)
        turn_start_mono -= continuation.active_wall_ms / 1000
        state.suspension_reason = ""
    if state_capture is not None:
        state_capture.append(state)
    # Expose the budget caps on the turn state so ``emit_stage`` stamps
    # them on every stage payload. The transport uses them to render
    # graphical counters (pip rows / sparklines) against the correct
    # denominator. ``max_tool_iterations`` is the global iteration cap;
    # ``max_tool_calls`` comes from the per-turn ``TurnBudget`` (0 =
    # unlimited, in which case the transport falls back to a saturating
    # counter).
    state.max_iterations = max_tool_iterations
    state.max_tool_calls = turn_budget.max_tool_calls if turn_budget is not None else 0
    state.intra_turn_compaction.turn_token_envelope = (
        turn_budget.max_total_tokens if turn_budget is not None else 0
    )
    state.max_handoffs = _kernel_settings.max_handoffs_per_turn
    # ── Completion-contract state (sub-turns AND parent) ──────────
    # Resolve the mode's required side-effecting capabilities once at
    # turn start so the budget briefing and the midpoint write-nudge can
    # name them without re-resolving every iteration, and so the Phase-3
    # parent-turn receipt check (Phase 8) validates the parent against
    # the same contract fork children are held to.
    # ``mode_completion_effects`` is the canonical resolver shared with
    # the child-turn classifier, so the briefing names the same action
    # tools the validator checks — including ``mode_allowlist``-admitted
    # operations the old authored-only resolver missed. Refreshed on
    # every mid-turn mode handoff so the contract follows the mode the
    # turn actually ends in.
    if sub_turn_kind:
        state.sub_turn_kind = sub_turn_kind
    try:
        state.action_tool_ids = mode_completion_effects(mode_id, mcp_pool=pool)
    except Exception:  # pylint: disable=broad-except
        state.action_tool_ids = set()
    on_stage_hook = hooks.lifecycle.on_stage

    # Turn-runner guard caps, read once from the kernel settings singleton
    # (``kernel.config.Settings``). The three referenced multiple times
    # per turn are bound to locals to avoid repeated attribute lookups in
    # the hot loop; the rest are read directly from ``_kernel_settings``
    # at their single use site. See the Settings fields for env-var
    # overrides and the incidents each cap guards against.
    max_handoffs_per_turn = _kernel_settings.max_handoffs_per_turn
    hint_override_limit = _kernel_settings.hint_override_limit
    # The fork fan-out passes ``YieldPolicy(allowed=False)`` here so a fork
    # child's ``yield`` tool surface and lifecycle resolution enforce the
    # no-ask invariant. ``None`` (foreground / non-fork path) means
    # ``_resolve_yield_policy`` reads the mode's authored ``yield_policy``.

    # ── Unified routing applier (Phase 3) ─────────────────────────────
    # The routing context bundles the host/session identity once so every
    # handoff origin (planner entry op, model transition_stage, forced
    # synthesis) saves the coordinator decision under the same identity via
    # ``kernel.turn_phases._routing``.
    routing_ctx = RoutingContext(
        query=query,
        surface_id=str(hooks.identity.surface_id or ""),
        conversation_id=str(hooks.identity.conversation_id or ""),
        user_id=str(hooks.identity.user_id or ""),
        session_plan_digest=str(hooks.identity.session_plan_digest or ""),
    )

    async def emit_stage(label: str, data: dict[str, Any] | None = None) -> None:
        await emit_stage_fn(state, on_stage_hook, log, label, data)

    # ── Tool-output streaming wiring ────────────────────────────────
    # Pack tools that declare ``stream_output: true`` publish incremental
    # operator-visible lines on the ``lisa.tool_output`` event-bus topic
    # (``ctx.event_bus``). When a bus is present, the host-side subscriber
    # re-emits each line through the same ``on_stage`` hook as a
    # ``tool_output`` stage event so transports can render a live scrolling
    # region. Without a bus (headless tests, MCP server) this is a no-op —
    # the tool's publish call simply finds no subscribers.
    # See ``_wire_tool_output_events``.
    tool_output_bus, emit_tool_output = _wire_tool_output_events(
        state=state,
        hooks=hooks,
        on_stage_hook=on_stage_hook,
        emit_tool_output_fn=emit_tool_output_fn,
        log=log,
    )

    # ── Fork hook wiring ──────────────────────────────────────────────
    # Build the ``fork_fn`` closure that the pack-level ``fork`` operation
    # calls via ``ctx.host.fork(spec)``. Built after ``emit_stage`` is
    # defined (unlike ``delegate_fn``) because the fan-out emits fork
    # stage events through it. See ``_wire_fork_fn``.
    fork_fn = _wire_fork_fn(
        hooks=hooks,
        pool=pool,
        resolve_model=resolve_model,
        complete=complete,
        exec_op=exec_op,
        turn_budget=turn_budget,
        execution_policy=execution_policy,
        turn_start_mono=turn_start_mono,
        logger_override=logger_override,
        emit_stage=emit_stage,
        max_tool_iterations=max_tool_iterations,
    )

    async def mcp_tool_executor(tool_id: str, _ctx: Any) -> ToolResult:
        return await mcp_tool_executor_fn(tool_id, _ctx, pool)

    return _TurnInfrastructure(
        delegate_fn=delegate_fn,
        ledger=ledger,
        turn_start_mono=turn_start_mono,
        state=state,
        on_stage_hook=on_stage_hook,
        max_handoffs_per_turn=max_handoffs_per_turn,
        hint_override_limit=hint_override_limit,
        yield_policy_override=yield_policy_override,
        routing_ctx=routing_ctx,
        emit_stage=emit_stage,
        tool_output_bus=tool_output_bus,
        emit_tool_output=emit_tool_output,
        fork_fn=fork_fn,
        mcp_tool_executor=mcp_tool_executor,
        resolve_iteration_model_fn=resolve_iteration_model_fn,
        record_model_usage_fn=record_model_usage_fn,
        budget_forces_final_fn=budget_forces_final_fn,
        emit_stage_fn=emit_stage_fn,
        emit_tool_output_fn=emit_tool_output_fn,
        mcp_tool_executor_fn=mcp_tool_executor_fn,
    )


class _TurnSurfaceAssembly(NamedTuple):
    """The ordered result of the pre-loop tool-surface and message assembly.

    Positional order is load-bearing: ``run_turn`` unpacks it positionally.
    """

    early_return: TurnResult | None
    tool_schemas: list[dict[str, Any]]
    operation_catalog: Any
    tool_catalog: Any
    capability_manifest: Any
    sys_segments: SystemPromptSegments
    chain_advance_guidance: str
    stalled_write_guidance: str
    routing_hint: str
    system_prompt: str
    user_context: str
    memory_snippet: str
    messages: list[dict[str, Any]]
    preferred_model_id: str | None
    model_def: Any
    pregate_iteration1_model: Any
    pregate_decision: Any


async def _assemble_turn_surface_and_messages(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    pool: MCPToolPool,
    mode_id: str,
    query: str,
    mode_config: Any,
    pre_briefing: str,
    system_prompt: str,
    system_prompt_parts: tuple[str, str] | None,
    suppress_routing_hint: bool,
    yield_policy_override: YieldPolicy | None,
    preferred_model_id: str | None,
    resolve_model: Callable[[str], Any],
    complete: Callable[..., Awaitable[Any]],
    exec_op: Any,
    mcp_tool_executor: Any,
    delegate_fn: Any,
    fork_fn: Any,
    turn_budget: TurnBudget | None,
    resolve_iteration_model_fn: Any,
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    log: logging.Logger,
    continuation: TurnContinuation | None = None,
) -> _TurnSurfaceAssembly:
    """Assemble the turn's tool surface, context, and seeded messages.

    Runs the pre-loop assembly: tool-surface build + capability-manifest
    compilation, durable position hydration, routing-hint initialization,
    user-context assembly, opportunistic memory recall, and the
    messages/model preamble (pre-gate router escalation + capability
    gate). ``early_return`` is non-None only when the capability gate
    blocked the turn; the caller returns it verbatim.
    """
    # Build the tool surface for this turn via the single shared assembler
    # (kernel.turn_phases._tool_schemas.build_tool_surface). The post-handoff
    # rebuild path calls the same function, so a mode's surface at turn start
    # is byte-identical to its surface after a mid-turn handoff — the
    # 2026-08-06 ``okf`` loop (rebuild dropped ``transition_stage``) and the
    # latent yield-drop (rebuild never advertised ``yield``) both came from
    # the two paths drifting apart.
    #
    # Done BEFORE assemble_user_context so the capability manifest reflects
    # exactly what the model will see this turn (closes the Tooling Paradox:
    # self-knowledge context now matches the injected function schema).
    #
    # ``yield`` advertisement follows the resolved policy: advertised whenever
    # the mode's ``yield_policy`` allows it (``allowed=True``, the default for
    # chat modes) OR when the mode names a ``fallback_mode``. When the model
    # calls ``yield``, the dispatch loop intercepts it (same pattern as
    # ``transition_stage``) — it does NOT dispatch to any executor; it breaks
    # the loop with the question as the turn content. The thread entry is
    # stamped ``yielded=True`` + ``yield_question`` for durable resume.
    #
    # Unified FSM routing: ``transition_stage`` is advertised when the mode
    # has routing targets (inter-mode handoffs) — computed inside the
    # assembler. Intra-mode workflow stages are retired; there is no stage
    # graph to advertise.
    has_routing_targets = bool(get_routing_targets(mode_id)) if mode_config else False
    _yield_policy_for_tools = _resolve_yield_policy(mode_config, yield_policy_override)
    tool_schemas, tool_prune_stats = await build_tool_surface(
        mode_config,
        pool=pool,
        yield_policy=_yield_policy_for_tools,
        active_pack_owner_ids=hooks.services.active_pack_owner_ids,
    )
    operation_catalog = get_operation_catalog()
    tool_catalog = get_tool_catalog()
    log.info(
        "tool schema mode=%s in=%d out=%d dup=%d disallowed=%d invalid=%d "
        "has_routing=%s names=[%s]",
        mode_id,
        tool_prune_stats["input_count"],
        tool_prune_stats["output_count"],
        tool_prune_stats["dropped_duplicate"],
        tool_prune_stats["dropped_disallowed"],
        tool_prune_stats["dropped_invalid"],
        has_routing_targets,
        ", ".join(_tool_schema_name(s) for s in tool_schemas),
    )

    # Compile a deterministic capability manifest from the final tool payload
    # so the model's self-knowledge context matches what it can actually call.
    capability_manifest = compile_capability_manifest(tool_schemas, mode_config=mode_config)
    if continuation is not None:
        if (mode_config.model_dump_json() if mode_config else "") != continuation.mode_config_json:
            raise ValueError("Paused mode configuration changed; cannot resume its execution.")
        messages = state.messages
        if messages is None:
            raise ValueError("Continuation has no conversation.")
        model_def = resolve_model(
            continuation.resident_model_id or continuation.preferred_model_id or "default"
        )
        state.mode_model_def = model_def
        state.effective_model = model_def
        return _TurnSurfaceAssembly(
            None,
            tool_schemas,
            operation_catalog,
            tool_catalog,
            capability_manifest,
            continuation.restore_segments(),
            continuation.chain_guidance,
            continuation.stalled_guidance,
            continuation.routing_hint,
            str(messages[0].get("content", "")),
            "",
            "",
            messages,
            continuation.preferred_model_id,
            model_def,
            None,
            None,
        )

    # ── Durable position hydration ─────────────────────────────────────
    # When a ``WorkflowPosition`` is wired, hydrate ``chain_satisfied`` from
    # its ``completed_steps`` so a resumed turn does not re-suggest
    # already-completed chain steps. The position is the durable form of this
    # accumulator; ``chain_satisfied`` is its in-memory projection. Runs
    # BEFORE the routing-hint computation so the hint sees the hydrated
    # gap (the remaining consumer intents, not the already-done producers).
    # This is the fix for the glm-5.2 self-assessment stall: after
    # ``proceed``, the position's completed research/write steps are
    # rehydrated and the router names the remaining consumer (coding) as the
    # gap instead of re-offering the first producer (search).
    _hydrate_position_chain_satisfied(
        hooks=hooks,
        chain_satisfied=state.chain_satisfied,
    )

    # Seed the typed prompt-segment registry from the stable harness +
    # session + customization + mode + stage base assembled above. Any
    # routing hint below lands as an ephemeral segment on top of it.
    # With ``assemble_system_prompt_parts`` wired, the base is factored
    # into an invariant head (S0) and a mode tail (S1) so a mid-turn
    # handoff swaps only the tail
    # (docs/design-safe-handoff-prompt-layout.md).
    if system_prompt_parts is not None:
        _sys_segments = SystemPromptSegments.from_parts(*system_prompt_parts)
    else:
        _sys_segments = SystemPromptSegments.from_base(system_prompt)

    # Unified FSM routing: capability-manifest-aware proactive hint injection.
    # Compare the manifest against the user's query — if the current mode
    # lacks tools the query seems to need, inject a routing hint into the
    # system prompt. This is proactive (zero wasted iterations) and zero-cost
    # when the current mode can handle the request. See docs/ROUTING_RFC_HANDOFF.md.
    #
    # Suppressed for fork children: a fork child already runs in its target
    # mode by design. A hint telling it to hand off again creates a loop
    # (the child sees the original multi-intent query, detects intents its
    # mode doesn't satisfy, and is told to re-route — which a weak/strict
    # model turns into an invalid-content 500). See _run_fork_child_turn.
    # Phase 7 (one control channel): the post-handoff chain-advance
    # directive rides the per-iteration lifecycle briefing instead of a
    # synthesized ``user`` message. Set when a handoff leaves a non-empty
    # routing hint (the chain is in flight); cleared when the chain
    # completes or the hint is suppressed. Persistent across iterations —
    # the briefing rebuild re-injects it every iteration until cleared.
    _chain_advance_guidance = ""
    # One-shot stalled-write rescue directive (the 2026-09-02
    # write-announcement loop): set when a natural completion announces a
    # write while the receipt ledger shows zero write attempts. Rides the
    # per-iteration lifecycle briefing for exactly one iteration; cleared
    # after the next model call regardless of outcome.
    _stalled_write_guidance = ""
    routing_hint, system_prompt = await _init_turn_routing_hint(
        state=state,
        hooks=hooks,
        mode_id=mode_id,
        query=query,
        mode_config=mode_config,
        capability_manifest=capability_manifest,
        preferred_model_id=preferred_model_id,
        suppress_routing_hint=suppress_routing_hint,
        system_prompt=system_prompt,
        sys_segments=_sys_segments,
        log=log,
    )

    # Reassemble user context with the full capability manifest (built
    # after tool surface assembly). The early pass used ``None`` so the
    # planner entry op could see the thread excerpt; this pass adds the
    # capability block for the model's self-knowledge context.
    user_context = assemble_user(mode_id, query, pre_briefing, capability_manifest)

    # ── Pre-turn memory recall ────────────────────────────────────────
    # Opportunistic: fires recall_memory before the model call so Lisa
    # surfaces relevant memories in the user message. Gated on
    # memory_recall_enabled and a minimum query length so trivial queries
    # ("ok", "thanks") don't waste a backend round-trip. A down memory
    # backend is logged and swallowed — it never blocks the turn.
    memory_snippet = await _pre_turn_memory_recall(
        hooks=hooks,
        mode_id=mode_id,
        query=query,
        resolve_model=resolve_model,
        complete=complete,
        exec_op=exec_op,
        mcp_tool_executor=mcp_tool_executor,
        delegate_fn=delegate_fn,
        fork_fn=fork_fn,
        log=log,
    )

    # ── Messages/model preamble ─────────────────────────────────────
    # Messages seeding, user-message assembly, model resolution, pre-gate
    # router escalation, and the capability gate live in
    # ``_prepare_turn_messages_and_model``. An early return from it is a
    # capability-gate block.
    _preamble = _prepare_turn_messages_and_model(
        state=state,
        hooks=hooks,
        mode_id=mode_id,
        query=query,
        mode_config=mode_config,
        pre_briefing=pre_briefing,
        memory_snippet=memory_snippet,
        user_context=user_context,
        sys_segments=_sys_segments,
        preferred_model_id=preferred_model_id,
        resolve_model=resolve_model,
        resolve_iteration_model_fn=resolve_iteration_model_fn,
        turn_budget=turn_budget,
        log=log,
    )
    if isinstance(_preamble, TurnResult):
        return _TurnSurfaceAssembly(
            _preamble,
            tool_schemas,
            operation_catalog,
            tool_catalog,
            capability_manifest,
            _sys_segments,
            _chain_advance_guidance,
            _stalled_write_guidance,
            routing_hint,
            system_prompt,
            user_context,
            memory_snippet,
            [],
            None,
            None,
            None,
            None,
        )
    (
        messages,
        preferred_model_id,
        model_def,
        _pregate_iteration1_model,
        _pregate_decision,
    ) = _preamble
    return _TurnSurfaceAssembly(
        None,
        tool_schemas,
        operation_catalog,
        tool_catalog,
        capability_manifest,
        _sys_segments,
        _chain_advance_guidance,
        _stalled_write_guidance,
        routing_hint,
        system_prompt,
        user_context,
        memory_snippet,
        messages,
        preferred_model_id,
        model_def,
        _pregate_iteration1_model,
        _pregate_decision,
    )


@dataclass(frozen=True, slots=True)
class _TurnLoopSetup:
    record_model_usage: Any
    budget_forces_final: Any
    resolve_iteration_model: Any


def _prepare_turn_loop(
    *,
    state: _TurnState,
    mode_id: str,
    mode_config: Any,
    hooks: TurnHooks,
    turn_budget: TurnBudget | None,
    turn_start_mono: float,
    preferred_model_id: str | None,
    resolve_model: Callable[[str], Any],
    model_def: Any,
    query: str,
    record_model_usage_fn: Any,
    budget_forces_final_fn: Any,
    pregate_iteration1_model: Any,
    pregate_decision: Any,
    resolve_iteration_model_fn: Any,
    log: logging.Logger,
    continuation: TurnContinuation | None = None,
) -> _TurnLoopSetup:
    """Seed per-turn routing counters and bind loop-scoped model helpers."""
    if continuation is None:
        state.chain_satisfied = set()
        if mode_config is not None:
            state.chain_satisfied.update(mode_config.satisfies_intents)
        state.step_iteration = 0
        state.step_tool_calls = 0
        state.stage_checkpoint_step = ""
        state.stage_checkpoint_kind = ""
    return _TurnLoopSetup(
        record_model_usage=_wire_record_model_usage(
            state=state,
            mode_id=mode_id,
            record_model_usage_fn=record_model_usage_fn,
        ),
        budget_forces_final=_wire_budget_forces_final(
            state=state,
            turn_budget=turn_budget,
            turn_start_mono=turn_start_mono,
            budget_forces_final_fn=budget_forces_final_fn,
        ),
        resolve_iteration_model=_wire_resolve_iteration_model(
            state=state,
            hooks=hooks,
            preferred_model_id=preferred_model_id,
            resolve_model=resolve_model,
            model_def=model_def,
            query=query,
            mode_id=mode_id,
            turn_budget=turn_budget,
            log=log,
            pregate_iteration1_model=pregate_iteration1_model,
            pregate_decision=pregate_decision,
            resolve_iteration_model_fn=resolve_iteration_model_fn,
        ),
    )


@dataclass(frozen=True, slots=True)
class _PreparedToolCall:
    action: _LoopControl
    tools_dispatched: bool
    tool_name: str = ""
    tool_arguments: Any = None
    tool_call_id: str = ""
    tool_kind: str = ""
    tool_dispatch_started: float = 0.0
    recovery_item_id: str | None = None
    recovery_retry_policy: str = ""


def _batch_contains_expected_tool(
    state: _TurnState,
    tool_calls: list[dict[str, Any]],
    current_call_id: str,
) -> bool:
    """Return True when another call in this batch is the expected tool.

    The forced-action enforcer decides whether the model refused to execute a
    deterministic routing decision. A refusal is a property of the *batch*, not
    of one call: a model that emits ``bash_run`` and ``transition_stage`` in
    one parallel block did execute the decision. Judging calls one at a time in
    order let the non-expected sibling increment the counter and reach the cap
    before the compliant call was ever seen, so the kernel synthesized a
    handoff asserting the model never called ``transition_stage`` over a batch
    that contained it (observed 2026-10-27T18:12Z).

    Excludes the call being inspected (``current_call_id``) so the caller's own
    name comparison stays the single source of truth for that case.
    """
    forced = state.forced_action
    if forced is None:
        return False
    for candidate in tool_calls:
        if str(candidate.get("id") or "") == current_call_id:
            continue
        name, _arguments = openai_tool_call_to_mcp(candidate)
        if name == forced.expected_tool:
            return True
    return False


async def _prepare_tool_call_dispatch(
    *,
    tool_call: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    synthesized_forced: bool,
    mode_id: str,
    query: str,
    state: _TurnState,
    effective_model_def: Any,
    ledger: CallLedger,
    messages: list[dict[str, Any]],
    operation_catalog: Any,
    tool_catalog: Any,
    execution_policy: ExecutionPolicy | None,
    hooks: TurnHooks,
    max_tool_iterations: int,
    pool: MCPToolPool | None,
    emit_stage: Callable[..., Awaitable[None]],
    log: logging.Logger,
) -> _PreparedToolCall:
    tool_name, tool_arguments = openai_tool_call_to_mcp(tool_call)
    tool_call_id = str(tool_call.get("id") or "")
    if _handle_truncated_tool_arguments(
        state=state,
        mode_id=mode_id,
        tool_name=tool_name,
        tool_arguments=tool_arguments,
        tool_call_id=tool_call_id,
        ledger=ledger,
        messages=messages,
        log=log,
    ):
        return _PreparedToolCall(_ContinueIteration(), True)

    if synthesized_forced and _abort_synthesized_call_missing_params(
        state=state,
        mode_id=mode_id,
        tool_name=tool_name,
        tool_arguments=tool_arguments,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
        log=log,
    ):
        return _PreparedToolCall(_BreakIteration(), False)

    tool_name, tool_arguments = _enforce_forced_action_on_dispatch(
        hooks=hooks,
        state=state,
        mode_id=mode_id,
        query=query,
        tool_call=tool_call,
        tool_name=tool_name,
        tool_arguments=tool_arguments,
        batch_has_expected=_batch_contains_expected_tool(state, tool_calls, tool_call_id),
        log=log,
        count_non_compliant_batch=tool_call is tool_calls[0],
    )
    from kernel.capability import resolve_capability_for_turn_limit

    target_def = resolve_capability_for_turn_limit(
        tool_name,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
    )
    max_calls = int(getattr(target_def, "max_calls_per_turn", 0) or 0) if target_def else 0
    max_calls = resolve_capability_invocation_limit(execution_policy, tool_name, max_calls)
    refusal_text = ""
    dispatch_effect = str(getattr(target_def, "effect", "") or "")
    if not dispatch_effect:
        spec_fn = getattr(pool, "tool_spec", None) if pool is not None else None
        spec = spec_fn(tool_name) if spec_fn is not None else None
        dispatch_effect = (
            "read" if spec is not None and bool(getattr(spec, "read_only_hint", False)) else "write"
        )
    if dispatch_effect != "read":
        project_messages = hooks.context.project_messages
        projector = (
            (
                lambda source, *, budget_bytes: project_messages(
                    source, hooks.identity.task_id, budget_bytes=budget_bytes
                )
            )
            if project_messages is not None
            else None
        )
        completion_max_tokens = (
            state.request_context_budget.completion_tokens
            if state.request_context_budget is not None
            else _effective_completion_max_tokens(
                effective_model_def,
                mode_budget_tokens=int(
                    getattr(state.mode_config, "completion_budget_tokens", 0) or 0
                ),
            )
        )
        refusal_text = tool_dispatch_refusal(
            state=state,
            messages=messages,
            model_def=effective_model_def,
            tools=state.tool_schemas or None,
            max_tokens=completion_max_tokens,
            projector=projector,
            counter=partial(_count_resident_request, state=state, hooks=hooks),
        )
        if refusal_text:
            log.warning(
                "refusing proposed %s dispatch at fitted context ceiling (mode=%s, breaker=%s)",
                tool_name,
                mode_id,
                state.truncation_tripped,
            )
    refusal_text = refusal_text or _deref_budget_refusal(
        state=state,
        tool_name=tool_name,
        tool_arguments=tool_arguments,
        tool_def=target_def,
    )
    if refusal_text:
        log.warning(
            "refusing dereference call %s after deref budget exceeded (mode=%s)",
            tool_name,
            mode_id,
        )
    elif ledger.is_exhausted(tool_name, max_calls):
        state.capability_limit_hit = True
        refusal_text = f"Tool '{tool_name}' has reached its per-turn call limit ({max_calls})."
    if refusal_text:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": refusal_text,
            }
        )
        # A rejected call still produced a tool-result message; keep the
        # outer loop alive so the model can observe the cap and finalize
        # instead of being mistaken for a natural empty completion.
        return _PreparedToolCall(_ContinueIteration(), True)

    (
        tool_kind,
        tool_dispatch_started,
        recovery_item_id,
        recovery_retry_policy,
    ) = await _begin_tool_dispatch(
        state=state,
        hooks=hooks,
        mode_id=mode_id,
        max_tool_iterations=max_tool_iterations,
        tool_name=tool_name,
        tool_arguments=tool_arguments,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
        pool=pool,
        emit_stage=emit_stage,
        log=log,
    )
    # ── Withhold effectful dispatch when the recovery record failed ──────
    # ``_begin_recovery_record`` is best-effort: a persistence error is
    # logged and swallowed, leaving ``recovery_item_id`` empty. Effectful
    # work must not start with no durable record of it, so a non-``safe``
    # retry policy with no work-item id is refused here. The retry policy is
    # resolved before ``begin`` is attempted, so it still describes the
    # call's effect when the begin fails. Read-only (``safe``) work proceeds:
    # losing its record cannot leave an unrecorded mutation behind.
    if (
        hooks.services.recovery_service is not None
        and not recovery_item_id
        and recovery_retry_policy != "safe"
    ):
        log.warning(
            "withholding effectful dispatch of %s: no recovery record was persisted",
            tool_name,
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": (
                    f"Tool '{tool_name}' was not run: the harness could not persist "
                    "a recovery record for it, so an effectful call cannot be "
                    "safely started. Nothing was executed. Retry the call, or "
                    "report the recovery-store failure if it persists."
                ),
            }
        )
        # A withheld call still produced a tool-result message; keep the outer
        # loop alive so the model can observe the refusal and finalize instead
        # of being mistaken for a natural empty completion.
        return _PreparedToolCall(_ContinueIteration(), True)
    return _PreparedToolCall(
        _DispatchToolBatch(),
        True,
        tool_name,
        tool_arguments,
        tool_call_id,
        tool_kind,
        tool_dispatch_started,
        recovery_item_id,
        recovery_retry_policy,
    )


@dataclass(frozen=True, slots=True)
class _EmptyCompletionResult:
    tool_calls: list[dict[str, Any]]
    synthesized_forced: bool
    pre_handoff_text: str
    content: str
    content_source: str
    turn_reasoning_text: str
    yielded: bool
    stalled_write_guidance: str
    action: _LoopControl


async def _resolve_empty_completion_for_dispatch(
    *,
    hooks: TurnHooks,
    tool_calls: list[dict[str, Any]],
    synthesized_forced: bool,
    yielded: bool,
    state: _TurnState,
    mode_id: str,
    query: str,
    completion: Any,
    assistant_msg: dict[str, Any],
    pre_handoff_text: str,
    pending_yield: YieldAction | None,
    content: str,
    content_source: str,
    turn_reasoning_text: str,
    stalled_write_guidance: str,
    budget_forces_final: Callable[[], bool],
    yield_policy_override: YieldPolicy | None = None,
    mode_config: Any,
    operation_catalog: dict[str, Any],
    tool_catalog: dict[str, Any],
    turns_in_stage: int,
    max_tool_iterations: int,
    log: logging.Logger,
) -> _EmptyCompletionResult:
    if tool_calls:
        return _EmptyCompletionResult(
            tool_calls,
            synthesized_forced,
            pre_handoff_text,
            content,
            content_source,
            turn_reasoning_text,
            yielded,
            stalled_write_guidance,
            _DispatchToolBatch(),
        )
    (
        tool_calls,
        synthesized_forced,
        pre_handoff_text,
        content,
        content_source,
        turn_reasoning_text,
        yielded,
        stalled_write_guidance,
        action,
    ) = await _process_empty_completion(
        hooks=hooks,
        state=state,
        mode_id=mode_id,
        query=query,
        completion=completion,
        assistant_msg=assistant_msg,
        pre_handoff_text=pre_handoff_text,
        pending_yield=pending_yield,
        content=content,
        content_source=content_source,
        turn_reasoning_text=turn_reasoning_text,
        stalled_write_guidance=stalled_write_guidance,
        budget_forces_final=budget_forces_final,
        mode_config=mode_config,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
        turns_in_stage=turns_in_stage,
        max_tool_iterations=max_tool_iterations,
        log=log,
        yield_policy_override=yield_policy_override,
    )
    return _EmptyCompletionResult(
        tool_calls,
        synthesized_forced,
        pre_handoff_text,
        content,
        content_source,
        turn_reasoning_text,
        yielded,
        stalled_write_guidance,
        action,
    )


async def _execute_prepared_tool_call(  # noqa: C901  # linear interception chain
    *,
    prepared: _PreparedToolCall,
    tool_call: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    state: _TurnState,
    hooks: TurnHooks,
    pool: MCPToolPool,
    ledger: CallLedger,
    execution_policy: ExecutionPolicy | None,
    turn_budget: TurnBudget | None,
    operation_catalog: Any,
    tool_catalog: Any,
    query: str,
    messages: list[dict[str, Any]],
    routing_ctx: RoutingContext,
    preferred_model_id: str | None,
    suppress_routing_hint: bool,
    yield_policy_override: YieldPolicy | None,
    hint_override_limit: int,
    max_handoffs_per_turn: int,
    max_tool_iterations: int,
    assemble_system: Callable[[str, str | None], str],
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    build_entry_ctx: Callable[..., Any],
    sys_segments: SystemPromptSegments,
    emit_stage: Callable[..., Awaitable[None]],
    exec_op: Callable[..., Awaitable[OperationResult]],
    log: logging.Logger,
) -> _LoopControl:
    """Apply yield/transition interception or execute a prepared capability."""
    try:
        yield_intercept = await _intercept_yield_tool_call(
            state=state,
            mode_id=state.active_mode_id,
            mode_config=state.mode_config,
            yield_policy_override=yield_policy_override,
            tool_name=prepared.tool_name,
            tool_arguments=prepared.tool_arguments,
            tool_call_id=prepared.tool_call_id,
            messages=messages,
            emit_stage=emit_stage,
            log=log,
        )
        if yield_intercept is not None:
            state.pending_yield, state.content = yield_intercept
            state.yielded = True
            return _BreakIteration()

        if prepared.tool_name == _TRANSITION_TOOL_NAME:
            transition = await _intercept_transition_stage(
                state=state,
                hooks=hooks,
                pool=pool,
                ledger=ledger,
                execution_policy=execution_policy,
                turn_budget=turn_budget,
                routing_ctx=routing_ctx,
                preferred_model_id=preferred_model_id,
                suppress_routing_hint=suppress_routing_hint,
                yield_policy_override=yield_policy_override,
                hint_override_limit=hint_override_limit,
                max_handoffs_per_turn=max_handoffs_per_turn,
                max_tool_iterations=max_tool_iterations,
                mode_id=state.active_mode_id,
                mode_config=state.mode_config,
                query=query,
                ctx=state.ctx,
                messages=messages,
                capability_manifest=state.capability_manifest,
                routing_hint=state.routing_hint,
                chain_advance_guidance=state.chain_advance_guidance,
                pending_yield=state.pending_yield,
                handoff_to=state.handoff_to,
                transitioned_to=state.transitioned_to,
                content=state.content,
                pre_handoff_text=state.pre_handoff_text,
                tool_calls=tool_calls,
                tool_call=tool_call,
                tool_name=prepared.tool_name,
                tool_arguments=prepared.tool_arguments,
                tool_call_id=prepared.tool_call_id,
                assemble_system=assemble_system,
                assemble_user=assemble_user,
                build_entry_ctx=build_entry_ctx,
                sys_segments=sys_segments,
                tool_schemas=state.tool_schemas,
                emit_stage=emit_stage,
                tool_dispatch_started=prepared.tool_dispatch_started,
                log=log,
            )
            state.active_mode_id = transition.mode_id
            state.mode_config = transition.mode_config
            state.ctx = transition.ctx
            state.tool_schemas = transition.tool_schemas
            state.capability_manifest = transition.capability_manifest
            state.routing_hint = transition.routing_hint
            state.chain_advance_guidance = transition.chain_advance_guidance
            if transition.pending_yield is not None:
                state.pending_yield = transition.pending_yield
            if transition.handoff_to is not None:
                state.handoff_to = transition.handoff_to
            state.transitioned_to = transition.transitioned_to
            state.content = transition.content
            state.pre_handoff_text = transition.pre_handoff_text
            return transition.action

        dispatch = await _dispatch_capability_and_track(
            tool_name=prepared.tool_name,
            tool_arguments=prepared.tool_arguments,
            tool_kind=prepared.tool_kind,
            ctx=state.ctx,
            state=state,
            ledger=ledger,
            pool=pool,
            operation_catalog=operation_catalog,
            tool_catalog=tool_catalog,
            exec_op=exec_op,
            hooks=hooks,
            recovery_item_id=prepared.recovery_item_id,
            recovery_retry_policy=prepared.recovery_retry_policy,
            build_recovery_identity_fn=_build_recovery_identity,
            messages=messages,
            tool_call_id=prepared.tool_call_id,
            mode_id=state.active_mode_id,
            emit_stage=emit_stage,
            log=log,
        )
        if dispatch["delegate_yield"] is not None:
            state.pending_yield = dispatch["delegate_yield"]
            state.content = state.pending_yield.question
            state.yielded = True
            return _BreakIteration()
    except ApprovalRequired:
        state.pending_approval_tool_call_id = prepared.tool_call_id
        state.pending_approval_recovery_item_id = prepared.recovery_item_id or ""
        raise

    tool_result_msg: dict[str, Any] = {
        "role": "tool",
        "tool_call_id": prepared.tool_call_id,
        "name": prepared.tool_name,
        "content": str(dispatch["tool_output"]),
    }
    thought_signature = tool_call.get("thought_signature")
    if not thought_signature:
        function_payload = tool_call.get("function")
        if isinstance(function_payload, dict):
            thought_signature = function_payload.get("thought_signature")
    if thought_signature:
        tool_result_msg["thought_signature"] = thought_signature
    messages.append(tool_result_msg)
    # Spill-on-arrival under pressure: once the live-array estimate crosses
    # the soft trigger, large results are ref'd out at delivery. Below that
    # threshold, results stay inline and request-fit projection handles
    # reductions only when needed. The estimator always observes the
    # resulting append.
    if state.intra_turn_compaction.enabled and should_spill_on_arrival(state=state):
        maybe_spill_tool_result(
            result_message=tool_result_msg,
            persist=hooks.tools.persist_tool_result,
            task_id=hooks.identity.task_id,
            preview_repeat_limit=state.intra_turn_compaction.preview_repeat_limit,
        )
    state.intra_turn_compaction_estimator.observe_append(tool_result_msg)
    record_dispatch_history(
        state=state,
        tool_def=tool_catalog.get(prepared.tool_name),
        tool_name=prepared.tool_name,
        tool_call_id=prepared.tool_call_id,
        params=prepared.tool_arguments,
        tool_result=dispatch["tool_result"],
        resident_content=str(tool_result_msg["content"]),
        log=log,
    )
    return _ContinueIteration()


async def _dispatch_turn_tool_calls(
    *,
    tool_calls: list[dict[str, Any]],
    synthesized_forced: bool,
    state: _TurnState,
    effective_model_def: Any,
    hooks: TurnHooks,
    pool: MCPToolPool,
    ledger: CallLedger,
    execution_policy: ExecutionPolicy | None,
    turn_budget: TurnBudget | None,
    operation_catalog: Any,
    tool_catalog: Any,
    query: str,
    messages: list[dict[str, Any]],
    routing_ctx: RoutingContext,
    preferred_model_id: str | None,
    suppress_routing_hint: bool,
    yield_policy_override: YieldPolicy | None,
    hint_override_limit: int,
    max_handoffs_per_turn: int,
    max_tool_iterations: int,
    assemble_system: Callable[[str, str | None], str],
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    build_entry_ctx: Callable[..., Any],
    sys_segments: SystemPromptSegments,
    emit_stage: Callable[..., Awaitable[None]],
    exec_op: Callable[..., Awaitable[OperationResult]],
    log: logging.Logger,
    continuation: TurnContinuation | None = None,
    suspend: Callable[..., None] | None = None,
) -> bool:
    """Dispatch one completion's tool calls and update transition state.

    Mode-surface values (active_mode_id, mode_config, ctx, tool_schemas,
    capability_manifest, routing_hint, chain_advance_guidance, pending_yield,
    handoff_to, transitioned_to, content, pre_handoff_text, yielded) live on
    ``state`` and are read/written in place — no pack/unpack round-trip.
    """
    tools_dispatched = False
    log.debug(
        "tool dispatch: iteration=%d tool_count=%d names=%s",
        state.iteration,
        len(tool_calls),
        [tc.get("function", {}).get("name", "?") for tc in tool_calls],
    )
    if tool_calls:
        state.forced_work_tool = ""

    start_index = continuation.pending_index if continuation is not None else 0
    for index in range(start_index, len(tool_calls)):
        tool_call = tool_calls[index]
        if continuation is not None and index == start_index:
            prepared = _PreparedToolCall(
                _DispatchToolBatch(),
                True,
                continuation.pending_tool_name,
                continuation.pending_tool_arguments,
                continuation.pending_tool_call_id,
                continuation.pending_tool_kind,
                time.monotonic(),
                continuation.pending_recovery_item_id,
                continuation.pending_recovery_retry_policy,
            )
        else:
            prepared = await _prepare_tool_call_dispatch(
                tool_call=tool_call,
                tool_calls=tool_calls,
                synthesized_forced=synthesized_forced,
                mode_id=state.active_mode_id,
                query=query,
                state=state,
                effective_model_def=effective_model_def,
                ledger=ledger,
                messages=messages,
                operation_catalog=operation_catalog,
                tool_catalog=tool_catalog,
                execution_policy=execution_policy,
                hooks=hooks,
                max_tool_iterations=max_tool_iterations,
                pool=pool,
                emit_stage=emit_stage,
                log=log,
            )
        tools_dispatched = tools_dispatched or prepared.tools_dispatched
        if isinstance(prepared.action, _BreakIteration):
            break
        if isinstance(prepared.action, _ContinueIteration):
            continue

        tools_dispatched = True
        try:
            action = await _execute_prepared_tool_call(
                prepared=prepared,
                tool_call=tool_call,
                tool_calls=tool_calls,
                state=state,
                hooks=hooks,
                pool=pool,
                ledger=ledger,
                execution_policy=execution_policy,
                turn_budget=turn_budget,
                operation_catalog=operation_catalog,
                tool_catalog=tool_catalog,
                query=query,
                messages=messages,
                routing_ctx=routing_ctx,
                preferred_model_id=preferred_model_id,
                suppress_routing_hint=suppress_routing_hint,
                yield_policy_override=yield_policy_override,
                hint_override_limit=hint_override_limit,
                max_handoffs_per_turn=max_handoffs_per_turn,
                max_tool_iterations=max_tool_iterations,
                assemble_system=assemble_system,
                assemble_user=assemble_user,
                build_entry_ctx=build_entry_ctx,
                sys_segments=sys_segments,
                emit_stage=emit_stage,
                exec_op=exec_op,
                log=log,
            )
        except ApprovalRequired as required:
            if suspend is not None:
                suspend(tool_calls, index, prepared, required)
            raise
        finally:
            if continuation is not None and index == start_index:
                state.ctx.approval_request_id = ""
        if isinstance(action, _BreakIteration):
            break

    return tools_dispatched


def _has_terminal_dispatch_failure(state: _TurnState, max_handoffs_per_turn: int) -> bool:
    return bool(
        state.entry_failed
        or state.plan_failed
        or _handoff_cap_exceeded(state.handoff_count, max_handoffs_per_turn)
        or (
            state.fork_results is not None
            and any(result.status != "ok" for result in state.fork_results)
        )
    )


def _interpret_natural_completion(
    *,
    completion: Any,
    state: _TurnState,
    mode_id: str,
    max_tool_iterations: int,
    content: str,
    content_source: str,
    turn_reasoning_text: str,
    log: logging.Logger,
) -> tuple[str, str, str]:
    """Select visible or quoted reasoning content for a natural completion."""
    visible_text, tail_caveat = reasoning_tail_excerpt(completion)
    content = visible_text or tail_caveat
    if tail_caveat:
        content_source = REASONING_TAIL_CONTENT_SOURCE
        turn_reasoning_text = str(
            getattr(completion, "reasoning_content", "")
            or getattr(completion, "reasoning", "")
            or ""
        )
    if not content:
        log.warning(
            "turn loop: model returned empty final completion "
            "(mode=%s, iteration=%d/%d, finish_reason=%s, "
            "tool_calls_total=%d) — harness will yield for redirect, "
            "not claim a budget hit",
            mode_id,
            state.iteration,
            max_tool_iterations,
            getattr(completion, "finish_reason", "unknown"),
            state.total_tool_calls,
        )
    return content, content_source, turn_reasoning_text


def _next_loop_action(
    *,
    state: _TurnState,
    max_tool_iterations: int,
    max_handoffs_per_turn: int,
) -> _LoopControl:
    """Decision point 1: the while-precondition, as one ordered pure function (F8).

    The turn loop's guard sequence is load-bearing: a single iteration passes
    through up to six sequential break/continue decision points, and which one
    fires first when several apply is the accumulated result of incident fixes,
    not an arbitrary choice. This function owns the first — the while-
    precondition — so its precedence is one auditable list instead of an
    anonymous six-way conjunction in the ``while`` header:

    1. ``_next_loop_action`` — this while-precondition (iteration cap,
       yielded, wall budget, stream stall, provider quota, terminal
       dispatch failure). ``ContinueIteration`` = proceed with the
       iteration; ``StopLoop`` = leave the loop before it starts.
    2. ``_apply_iteration_lifecycle_action`` — the lifecycle break
       (pause/stop/terminate/finish). Returns a bool break-flag because
       ``False`` means "proceed with this iteration", a meaning the
       ``LoopControl`` union has no variant for (``ContinueIteration``
       means skip the model call — a different action).
    3. the completion-``None`` break — wall budget expired mid-call.
    4. ``_resolve_empty_completion_for_dispatch`` — break/continue on an
       empty completion.
    5. ``_guard_repeated_tool_batch`` — stop/refuse on a repeated batch.
    6. ``_resolve_dispatch_loop_action`` — terminal dispatch failure or
       no-tools natural completion; returns ``LoopControl``.

    The order is pinned by ``test_loop_control_ordering.py``; changing it
    changes which guard wins when two fire in one iteration.
    """
    if state.iteration >= max_tool_iterations:
        reason = f"iteration cap reached (iteration={state.iteration})"
    elif state.yielded:
        reason = "turn already yielded"
    elif state.wall_budget_expired:
        reason = "wall budget expired"
    elif state.stream_stalled:
        reason = "stream stalled"
    elif state.provider_quota_exhausted:
        reason = "provider quota exhausted"
    elif _has_terminal_dispatch_failure(state, max_handoffs_per_turn):
        reason = "terminal dispatch failure"
    else:
        return _ContinueIteration()
    return _StopLoop(reason=reason)


def _resolve_dispatch_loop_action(
    *,
    state: _TurnState,
    max_handoffs_per_turn: int,
    tools_dispatched: bool,
    completion: Any,
    mode_id: str,
    max_tool_iterations: int,
    content: str,
    content_source: str,
    turn_reasoning_text: str,
    log: logging.Logger,
) -> tuple[_LoopControl, str, str, str]:
    """Decision point 6: terminal dispatch failure or no-tools natural completion.

    Returns the loop action in the ``LoopControl`` vocabulary (F8): a
    ``BreakIteration`` leaves the loop with the current content (terminal
    failure, or a natural completion with no tool calls); a
    ``ContinueIteration`` wraps to the next while-iteration (tools were
    dispatched — the model gets another completion). The content triple is
    data, not control, and stays a tuple.
    """
    if _has_terminal_dispatch_failure(state, max_handoffs_per_turn):
        return _BreakIteration(), content, content_source, turn_reasoning_text
    if tools_dispatched:
        return _ContinueIteration(), content, content_source, turn_reasoning_text
    content, content_source, turn_reasoning_text = _interpret_natural_completion(
        completion=completion,
        state=state,
        mode_id=mode_id,
        max_tool_iterations=max_tool_iterations,
        content=content,
        content_source=content_source,
        turn_reasoning_text=turn_reasoning_text,
        log=log,
    )
    return _BreakIteration(), content, content_source, turn_reasoning_text


def _apply_iteration_lifecycle_action(
    *,
    state: _TurnState,
    mode_id: str,
    max_handoffs_per_turn: int,
    lifecycle_action: Any,
    content: str,
    pending_operator_exit: Literal["", "paused", "stopped", "terminated"],
    cap_pause_reason: str,
    pending_yield: YieldAction | None,
    log: logging.Logger,
) -> tuple[
    bool,
    str,
    Literal["", "paused", "stopped", "terminated"],
    str,
    YieldAction | None,
    bool,
]:
    """Apply lifecycle output to turn locals and return loop controls.

    The sixth element carries ``strip_tools`` from
    ``_apply_lifecycle_action`` (True for a ``FinishAction`` that strips and
    for a forced yield) so the caller advertises no tools on that
    completion without re-deriving the rule from the action type.
    """
    (
        should_break,
        lifecycle_content,
        lifecycle_operator_exit,
        lifecycle_cap_pause,
        lifecycle_pending_yield,
        lifecycle_strip_tools,
    ) = _apply_lifecycle_action(
        state=state,
        mode_id=mode_id,
        max_handoffs_per_turn=max_handoffs_per_turn,
        lifecycle_action=lifecycle_action,
        log=log,
    )
    return (
        should_break,
        lifecycle_content or content,
        lifecycle_operator_exit or pending_operator_exit,
        lifecycle_cap_pause or cap_pause_reason,
        lifecycle_pending_yield or pending_yield,
        lifecycle_strip_tools,
    )


def _resolve_soft_accept(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    producer: str,
    mode_id: str,
    log: logging.Logger,
) -> tuple[TaskCompletionEvidence | None, bool]:
    """Decide the checked-commit soft-accept for a producer-less turn.

    The exception is granted on DECLARED INTENT, never on inference. An
    undeclared task is an ``implementation`` task (fail closed): a successful
    probe is not evidence of a committed change, so the block names the
    declaration that would have allowed the soft-accept and the operator
    override that grants it ad hoc. The remedy is a one-line authored edit,
    not a retry.

    The mutation guard keeps a misdeclared diagnostic safe: a diagnostic task
    that produced any ``write``/``external_write`` receipt blocks, so the
    worst an authoring mistake can do is a loud false-block, never a
    false-pass with changes on disk.
    """
    if hooks.identity.task_goal != "diagnostic":
        return (
            TaskCompletionEvidence(
                verified=False,
                reason=(
                    "This task declares `task_goal: implementation` (the default), "
                    f"so it must commit through `{producer}` but the turn never "
                    "invoked it. If this task is investigation only, append "
                    "`[task_goal: diagnostic]` to your message and re-run "
                    "(spacing and case are flexible)."
                ),
            ),
            False,
        )
    write_receipts = [
        receipt
        for receipt in state.effect_receipts
        if receipt.effect in ("write", "external_write")
    ]
    if write_receipts:
        return (
            TaskCompletionEvidence(
                verified=False,
                reason=(
                    "This task declares `task_goal: diagnostic`, but the turn made "
                    f"{len(write_receipts)} write(s); a diagnostic task must not "
                    "mutate the workspace. Commit the work through "
                    f"`{producer}`, or re-run the investigation without writes."
                ),
            ),
            False,
        )
    log.info(
        "checked_commit mode=%s produced no worktree and never attempted "
        "%s; task_goal=diagnostic with no writes, accepting as honest "
        "diagnostic work instead of blocking",
        mode_id,
        producer,
    )
    return None, True


async def _resolve_checked_commit_evidence(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    mode_config: Any,
    cap_pause_reason: str,
    pending_operator_exit: Literal["", "paused", "stopped", "terminated"],
    yielded: bool,
    log: logging.Logger,
) -> tuple[TaskCompletionEvidence | None, bool]:
    """Resolve the checked-commit evidence and the soft-accept flag.

    Called only for a ``task_completion="checked_commit"`` mode that did
    not yield. Returns ``(evidence, accepted_without_worktree)``.

    Soft-accept rule (2026-10-18 incident): the mode's checked-commit
    contract is a promise to COMMIT CODE, not to never run diagnostics in
    the mode. A turn that did real in-mode work without once invoking the
    worktree producer (e.g. the ``coding_execute`` diagnostic turns that
    probed the keyring chain) is honest non-worktree work — it completes
    cleanly, and the mode's contract is skipped in
    :func:`_apply_turn_completion_contract`. The exception is granted on
    DECLARED INTENT, never on inference: only a task whose ``task_goal`` is
    ``diagnostic`` may soft-accept, and only when the turn also made zero
    ``write``/``external_write`` receipts (the mutation guard). An undeclared
    task is an ``implementation`` task and must verify a commit, otherwise a
    successful probe plus "fixed" prose completes as verified with nothing
    committed and nothing checked (the 2026-10-25 F1 silent false-pass). The
    guard means a misdeclared diagnostic can only ever cause a false-block,
    never a false-pass with changes on disk. The block stays for the cases
    it exists for: the producer WAS attempted, the turn made NO tool
    calls (a zero-call turn claiming completion is the
    hallucinated-success case the contract exists to catch), or the turn
    was cap-paused mid-work (an interrupted executor turn still carries
    the checked-commit promise — the 2026-10-03 turns 477/478 regression
    keeps its diagnostic + footnote).

    An implementation turn that reuses a task-owned worktree from an earlier
    turn never calls the producer; it is verified through the task-scoped
    verifier before the soft-accept rule applies.
    """
    if mode_config is None or mode_config.task_completion != "checked_commit" or yielded:
        return None, False
    producer = mode_config.task_artifact_tool_id
    receipt_artifact_ids = tuple(
        sorted(
            {
                receipt.artifact_id
                for receipt in state.effect_receipts
                if receipt.artifact_id and bare_tool_name(receipt.capability_id) == producer
            }
        )
    )
    _producer_attempts = set(state.called_tool_names) | {
        bare_tool_name(name) for name in state.called_tool_names
    }
    verifier = hooks.services.verify_task_completion
    if (
        producer
        and not receipt_artifact_ids
        and not cap_pause_reason
        and not pending_operator_exit
        and state.total_tool_calls > 0
        and producer not in _producer_attempts
    ):
        # A multi-turn task may reuse a worktree an earlier turn produced; the
        # task-scoped verifier discovers it, so a verified commit completes the
        # turn before the producer-less soft-accept rule can block it.
        if (
            hooks.identity.task_goal != "diagnostic"
            and hooks.identity.task_id
            and verifier is not None
        ):
            evidence = await _verify_checked_commit(
                verifier=verifier,
                task_id=hooks.identity.task_id,
                producer=producer,
                receipt_artifact_ids=(),
                log=log,
            )
            if evidence.verified:
                return evidence, False
        return _resolve_soft_accept(
            state=state,
            hooks=hooks,
            producer=producer,
            mode_id=mode_id,
            log=log,
        )
    if not producer or len(receipt_artifact_ids) > 1:
        return (
            TaskCompletionEvidence(
                verified=False, reason="Cannot identify one worktree for this task."
            ),
            False,
        )
    if not hooks.identity.task_id or verifier is None:
        return (
            TaskCompletionEvidence(
                verified=False,
                reason="Task identity or checked-commit verifier is unavailable.",
            ),
            False,
        )
    evidence = await _verify_checked_commit(
        verifier=verifier,
        task_id=hooks.identity.task_id,
        producer=producer,
        receipt_artifact_ids=receipt_artifact_ids,
        log=log,
    )
    return evidence, False


async def _verify_checked_commit(
    *,
    verifier: Callable[[TaskCompletionRequest], Awaitable[TaskCompletionEvidence]],
    task_id: str,
    producer: str,
    receipt_artifact_ids: tuple[str, ...],
    log: logging.Logger,
) -> TaskCompletionEvidence:
    try:
        return await verifier(
            TaskCompletionRequest(
                task_id=task_id,
                origin_tool_id=producer,
                receipt_artifact_ids=receipt_artifact_ids,
            )
        )
    except Exception:
        log.exception("checked-commit verification failed for task %s", task_id)
        return TaskCompletionEvidence(
            verified=False,
            reason="Could not verify a current checked commit for this task.",
        )


async def _finalize_turn_result(
    *,
    state: _TurnState,
    hooks: TurnHooks,
    mode_id: str,
    query: str,
    mode_config: Any,
    mode_instruction: str,
    content: str,
    content_source: str,
    turn_reasoning_text: str,
    yielded: bool,
    pending_yield: YieldAction | None,
    pending_operator_exit: Literal["", "paused", "stopped", "terminated"],
    cap_pause_reason: str,
    handoff_to: str | None,
    transitioned_to: str | None,
    routing_hint: str,
    messages: list[dict[str, Any]],
    effective_model_def: Any,
    complete: Callable[..., Awaitable[Any]],
    record_model_usage: Callable[..., None],
    yield_policy_override: YieldPolicy | None,
    max_tool_iterations: int,
    sys_segments: SystemPromptSegments,
    assemble_system: Callable[[str, str | None], str],
    on_complete: Callable[[str, str, str, list[dict[str, Any]], list[Any]], Awaitable[None]],
    slice_outcomes: list[SliceOutcome],
    pre_handoff_text: str,
    fork_results: list[ForkChildResult] | None,
    log: logging.Logger,
    turn_budget: TurnBudget | None = None,
    turn_start_mono: float | None = None,
) -> TurnResult:
    """Resolve the final response and run post-turn completion effects."""
    # Remaining wall budget for the finalization tail (forced-final
    # completion, terminal-stage summary, verifier). ``None`` = no wall
    # bound. The tail's awaits previously ran unbounded, so an outer hard
    # cancel could land inside them and discard the whole turn's work (the
    # 2026-10-21 delegate incident — the child's edits were already
    # applied).
    deadline_s = _remaining_wall_seconds(
        turn_budget=turn_budget,
        turn_start_mono=turn_start_mono if turn_start_mono is not None else time.monotonic(),
    )
    if getattr(state, "capability_limit_hit", False) and not yielded and not content.strip():
        # The capability-cap yield is a fallback for a turn that ends with
        # NO content — the model kept calling the capped tool until the loop
        # broke empty. When the model recovered after a cap rejection and
        # produced a final answer, that answer wins: discarding it (the
        # 2026-10-17 turns 873/874 incident: fetch_page hit its 8-call cap
        # mid-turn, the model delegated research, rewrote the files, and
        # finished cleanly — then the finished answer was erased and
        # replaced with a fabricated "resource budget" question) converts a
        # recovered turn into a false exhaustion claim that persists to the
        # thread and re-fires on later turns.
        content = ""
    if not content:
        content, content_source, yielded, pending_yield = await _resolve_empty_turn_content(
            state=state,
            hooks=hooks,
            mode_id=mode_id,
            mode_config=mode_config,
            yield_policy_override=yield_policy_override,
            max_tool_iterations=max_tool_iterations,
            content=content,
            content_source=content_source,
            cap_pause_reason=cap_pause_reason,
            pending_yield=pending_yield,
            pending_operator_exit=pending_operator_exit,
            transitioned_to=transitioned_to,
            routing_hint=routing_hint,
            messages=messages,
            effective_model_def=effective_model_def,
            complete=complete,
            record_model_usage=record_model_usage,
            log=log,
            deadline_s=deadline_s,
        )

    # Terminal-stage closing summaries are gone with the stage FSM: a mode
    # handoff no longer parks the turn on a terminal stage, so there is no
    # stage instruction to close with.
    workflow_terminated = False

    # The verifier is worth bounding but not worth failing the turn for: a
    # spent wall budget skips it (evidence stays None — the completion
    # contract then treats the work as unverified, which an interrupted
    # turn already reports honestly).
    try:
        checked_commit_evidence, accepted_without_worktree = await _bound_by_wall_deadline(
            _resolve_checked_commit_evidence(
                state=state,
                hooks=hooks,
                mode_id=mode_id,
                mode_config=mode_config,
                cap_pause_reason=cap_pause_reason,
                pending_operator_exit=pending_operator_exit,
                yielded=yielded,
                log=log,
            ),
            deadline_s,
        )
    except TimeoutError:
        log.warning(
            "checked-commit verification skipped: turn wall budget spent (mode=%s)",
            mode_id,
        )
        checked_commit_evidence, accepted_without_worktree = None, False

    content, turn_blocked, block_origin, completion_contract = _apply_turn_completion_contract(
        state=state,
        mode_id=mode_id,
        mode_config=mode_config,
        content=content,
        yielded=yielded,
        checked_commit_evidence=checked_commit_evidence,
        log=log,
        accepted_without_worktree=accepted_without_worktree,
    )
    content, turn_blocked, block_origin = await _apply_output_guard(
        hooks=hooks,
        mode_id=mode_id,
        content=content,
        turn_blocked=turn_blocked,
        block_origin=block_origin,
        log=log,
    )

    await on_complete(mode_id, query, content, messages, list(state.effect_receipts))
    if not turn_blocked:
        post_turn_outcome = await _fire_slice(
            hooks=hooks,
            trigger=SliceMode.POST_TURN,
            slice_outcomes=slice_outcomes,
        )
        if post_turn_outcome is not None:
            hooks.lifecycle.last_slice_finished_at = time.monotonic()

    content = _append_post_turn_content(
        state=state,
        hooks=hooks,
        content=content,
        pre_handoff_text=pre_handoff_text,
        log=log,
    )
    return TurnResult(
        response_text=content,
        content_source=content_source,
        reasoning_text=turn_reasoning_text if content_source else "",
        tool_call_count=state.total_tool_calls,
        called_tool_names=set(state.called_tool_names),
        effect_receipts=list(state.effect_receipts),
        iteration_count=state.iteration,
        prompt_tokens=state.total_prompt_tokens,
        completion_tokens=state.total_completion_tokens,
        total_tokens=state.total_tokens,
        cached_tokens=state.total_cached_tokens,
        reasoning_tokens=state.total_reasoning_tokens,
        cache_creation_tokens=state.total_cache_creation_tokens,
        duration_ms=state.total_duration_ms,
        latency_ms=state.total_latency_ms,
        slice_outcomes=slice_outcomes,
        blocked=turn_blocked,
        block_origin=block_origin,
        completion_contract=completion_contract,
        transitioned_to=transitioned_to,
        handoff_to=handoff_to,
        departed_modes=list(state.departed_modes),
        fork_results=state.fork_results or fork_results,
        workflow_terminated=workflow_terminated,
        operator_exit=pending_operator_exit,
        yielded=pending_yield if yielded else None,
        per_model_usage=list(state.per_model_usage.values()),
        per_mode_usage=list(state.per_mode_usage.values()),
    )


def _save_dispatch_continuation(
    calls: list[dict[str, Any]],
    index: int,
    prepared: _PreparedToolCall | None,
    required: ApprovalRequired | None,
    *,
    capture: list[Any] | None,
    state: _TurnState,
    identity: TurnIdentity,
    query: str,
    segments: SystemPromptSegments,
    preferred_model_id: str | None,
    max_iterations: int,
    per_step_max_iterations: int,
    per_step_max_tool_calls: int,
    turn_budget: TurnBudget | None,
    execution_policy: ExecutionPolicy | None,
    suppress_routing_hint: bool,
    delegate_depth: int,
    mode_instruction: str,
    stalled_guidance: str,
    previous: TurnContinuation | None,
    turn_start_mono: float,
) -> None:
    if capture is None:
        return
    capture[1:] = [
        TurnContinuation(
            turn_id=identity.turn_id or mint_turn_id(),
            identity=identity,
            mode_id=state.active_mode_id,
            query=query,
            state_json=capture_state(state),
            context_json=state.ctx.model_dump_json(),
            mode_config_json=state.mode_config.model_dump_json() if state.mode_config else "",
            segments_json=capture_segments(segments),
            preferred_model_id=preferred_model_id,
            resident_model_id=str(
                getattr(state.mode_model_def or state.effective_model, "model_id", "") or ""
            ),
            max_iterations=max_iterations,
            per_step_max_iterations=per_step_max_iterations,
            per_step_max_tool_calls=per_step_max_tool_calls,
            turn_budget=turn_budget,
            execution_policy=execution_policy,
            suppress_routing_hint=suppress_routing_hint,
            delegate_depth=delegate_depth,
            mode_instruction=mode_instruction,
            chain_guidance=state.chain_advance_guidance,
            stalled_guidance=stalled_guidance,
            routing_hint=state.routing_hint,
            pre_handoff_text=state.pre_handoff_text,
            pending_calls=copy.deepcopy(calls),
            pending_index=index,
            pending_tool_name=prepared.tool_name if prepared else "",
            pending_tool_arguments=prepared.tool_arguments if prepared else {},
            pending_tool_kind=prepared.tool_kind if prepared else "",
            pending_tool_call_id=prepared.tool_call_id if prepared else "",
            pending_recovery_item_id=prepared.recovery_item_id if prepared else None,
            pending_recovery_retry_policy=prepared.recovery_retry_policy if prepared else "",
            approval_request_id=required.invocation.request_id if required else "",
            reason=state.suspension_reason or "approval",
            active_wall_ms=(time.monotonic() - turn_start_mono) * 1000,
            base_max_iterations=(
                previous.base_max_iterations or previous.max_iterations
                if previous is not None
                else max_iterations
            ),
            base_turn_budget=(
                previous.base_turn_budget or previous.turn_budget
                if previous is not None
                else turn_budget
            ),
        )
    ]


def _save_pause_continuation(
    suspend: Callable[..., None],
    *,
    state: _TurnState,
    operator_exit: str,
    cap_pause_reason: str,
) -> None:
    """Save the loop at the iteration boundary a pause broke before its model call."""
    if operator_exit != "paused":
        return
    state.suspension_reason = "cap" if cap_pause_reason else "pause"
    state.iteration -= 1
    state.step_iteration = max(0, state.step_iteration - 1)
    state.token_cap_hit = False
    try:
        suspend([], 0, None, None)
    finally:
        state.iteration += 1
        state.step_iteration += 1
        state.suspension_reason = ""


async def _run_turn_inner(  # noqa: PLR0915, PLR0912, C901  # restored dispatch shares the existing turn loop
    *,
    mode_id: str,
    query: str,
    hooks: TurnHooks,
    pool: MCPToolPool,
    resolve_model: Callable[[str], Any],
    complete: Callable[..., Awaitable[Any]],
    assemble_system: Callable[[str, str | None], str],
    assemble_user: Callable[[str, str, str, CapabilityManifest | None], str],
    exec_op: Callable[..., Awaitable[OperationResult]],
    on_complete: Callable[[str, str, str, list[dict[str, Any]], list[Any]], Awaitable[None]],
    mode_config: Any,
    max_tool_iterations: int,
    per_step_max_iterations: int,
    per_step_max_tool_calls: int,
    preferred_model_id: str | None,
    turn_budget: TurnBudget | None,
    execution_policy: ExecutionPolicy | None,
    logger_override: logging.Logger | None,
    suppress_routing_hint: bool = False,
    yield_policy_override: YieldPolicy | None = None,
    sub_turn_kind: str | None = None,
    delegate_depth: int = 0,
    stage_id_override: str | None = None,
    state_capture: list[Any] | None = None,
    continuation: TurnContinuation | None = None,
) -> TurnResult:
    """Inner turn loop that owns the MCPToolPool lifecycle via the caller."""

    _log = logger_override or logger

    # ── Turn infrastructure (state, wirings, caps, routing context) ──
    # Delegate/fork wirings, the call ledger, ``_TurnState`` seeding, the
    # guard caps, the routing context, and the stage/tool-output emitters
    # all live in ``_prepare_turn_infrastructure``.
    _infra = _prepare_turn_infrastructure(
        hooks=hooks,
        pool=pool,
        mode_id=mode_id,
        query=query,
        resolve_model=resolve_model,
        complete=complete,
        exec_op=exec_op,
        turn_budget=turn_budget,
        execution_policy=execution_policy,
        max_tool_iterations=max_tool_iterations,
        logger_override=logger_override,
        log=_log,
        sub_turn_kind=sub_turn_kind,
        delegate_depth=delegate_depth,
        yield_policy_override=yield_policy_override,
        state_capture=state_capture,
        continuation=continuation,
    )
    (
        _delegate_fn,
        ledger,
        turn_start_mono,
        _state,
        _on_stage_hook,
        _max_handoffs_per_turn,
        _hint_override_limit,
        _yield_policy_override,
        _routing_ctx,
        _emit_stage,
        _tool_output_bus,
        _emit_tool_output,
        _fork_fn,
        _mcp_tool_executor,
        _resolve_iteration_model_fn,
        _record_model_usage_fn,
        _budget_forces_final_fn,
        _emit_stage_fn,
        _emit_tool_output_fn,
        _mcp_tool_executor_fn,
    ) = (
        _infra.delegate_fn,
        _infra.ledger,
        _infra.turn_start_mono,
        _infra.state,
        _infra.on_stage_hook,
        _infra.max_handoffs_per_turn,
        _infra.hint_override_limit,
        _infra.yield_policy_override,
        _infra.routing_ctx,
        _infra.emit_stage,
        _infra.tool_output_bus,
        _infra.emit_tool_output,
        _infra.fork_fn,
        _infra.mcp_tool_executor,
        _infra.resolve_iteration_model_fn,
        _infra.record_model_usage_fn,
        _infra.budget_forces_final_fn,
        _infra.emit_stage_fn,
        _infra.emit_tool_output_fn,
        _infra.mcp_tool_executor_fn,
    )

    # ── Phase 1: Pre-turn (entry operations and plan execution) ───────
    # The entry-context builder closure lives in
    # ``_wire_build_entry_ctx`` (module-level factory binding the
    # executor/delegate/fork seams).
    # One-shot compaction-envelope diagnostics: emitted once per runner
    # invocation when the first model/window is known (reset on resume).
    _compaction_diag_emitted = False
    _build_entry_ctx = _wire_build_entry_ctx(
        hooks=hooks,
        mode_id=mode_id,
        query=query,
        resolve_model=resolve_model,
        complete=complete,
        exec_op=exec_op,
        mcp_tool_executor=_mcp_tool_executor,
        delegate_fn=_delegate_fn,
        fork_fn=_fork_fn,
        tool_output_bus=_tool_output_bus,
    )

    # ── Phase 1 run (entry phase, pre-turn ops, input guard) ───────
    # Early returns (entry early_return, input-guard block) come back as
    # ``early_return``; the updated query and suppress flag come back with
    # the early user context. See ``_run_turn_entry_sequence``.
    (
        _entry_early_return,
        query,
        suppress_routing_hint,
        _early_user_context,
        pre_briefing,
        system_prompt,
        slice_outcomes,
        mode_instruction,
        _,  # stage_instruction — consumed inside the helper
        ctx,
        _system_prompt_parts,
    ) = await _run_turn_entry_sequence(
        hooks=hooks,
        mode_id=mode_id,
        query=query,
        mode_config=mode_config,
        stage_id_override=stage_id_override,
        ledger=ledger,
        execution_policy=execution_policy,
        routing_ctx=_routing_ctx,
        preferred_model_id=preferred_model_id,
        caller_suppress_routing_hint=suppress_routing_hint,
        assemble_user=assemble_user,
        assemble_system=assemble_system,
        build_entry_ctx=_build_entry_ctx,
        plan_steps_to_workflow_steps_fn=_plan_steps_to_workflow_steps,
        promises_routing_contract_fn=_promises_routing_contract,
        resume_in_flight_target_fn=_resume_in_flight_target,
        run_mode_entry_operations_fn=run_mode_entry_operations,
        state=_state,
        log=_log,
        continuation=continuation,
    )
    if _entry_early_return is not None:
        return _entry_early_return

    # Tool-surface assembly, capability-manifest compilation, position
    # hydration, routing-hint initialization, user-context assembly,
    # memory recall, and the messages/model preamble all live in
    # ``_assemble_turn_surface_and_messages``. An early return from it
    # is a capability-gate block.
    (
        _surface_early_return,
        tool_schemas,
        operation_catalog,
        tool_catalog,
        capability_manifest,
        _sys_segments,
        _chain_advance_guidance,
        _stalled_write_guidance,
        routing_hint,
        system_prompt,
        _,  # user_context — consumed inside the helper
        _,  # memory_snippet — consumed inside the helper
        messages,
        preferred_model_id,
        model_def,
        _pregate_iteration1_model,
        _pregate_decision,
    ) = await _assemble_turn_surface_and_messages(
        state=_state,
        hooks=hooks,
        pool=pool,
        mode_id=mode_id,
        query=query,
        mode_config=mode_config,
        pre_briefing=pre_briefing,
        system_prompt=system_prompt,
        system_prompt_parts=_system_prompt_parts,
        suppress_routing_hint=suppress_routing_hint,
        yield_policy_override=_yield_policy_override,
        preferred_model_id=preferred_model_id,
        resolve_model=resolve_model,
        complete=complete,
        exec_op=exec_op,
        mcp_tool_executor=_mcp_tool_executor,
        delegate_fn=_delegate_fn,
        fork_fn=_fork_fn,
        turn_budget=turn_budget,
        resolve_iteration_model_fn=_resolve_iteration_model_fn,
        assemble_user=assemble_user,
        log=_log,
        continuation=continuation,
    )
    if _surface_early_return is not None:
        return _surface_early_return

    # ── Content-source marker ───────────────────────────────────────────
    # ``""`` (normal answer) until a user-facing extraction site surfaces
    # a reasoning-tail quote because the model returned no visible text.
    # Stamped onto ``TurnResult`` and the thread entry so playback surfaces
    # can distinguish a quoted-thinking excerpt from a model answer and
    # apply redaction/bounds to the full reasoning independently (the
    # thread log itself stays exhaustive at rest).
    # ── Full-reasoning accumulator ──────────────────────────────────────
    # Captures the complete reasoning text of the completion whose tail is
    # quoted in the surfaced caveat, so the thread entry can persist it
    # (exhaustive at rest) while playback redacts/bounds it.
    # ── Pre-handoff text accumulator ───────────────────────────────────
    # When a forced transition is synthesized (the model returned text but
    # no tool calls while a routing decision was pending), the model's
    # visible text from that iteration is captured here. Without this, the
    # next iteration in the target mode overwrites ``content`` and the
    # pre-transition text is silently lost (the 2026-09-17 incident: the
    # model generated a full command list in default mode, the kernel
    # forced a transition to shell, and the shell-mode iteration produced
    # only a summary referencing "the commands above" — the commands
    # themselves were discarded). Prepend to the final content so the
    # user sees the complete answer.
    content, _content_source, _turn_reasoning_text, _pre_handoff_text, _yielded = (
        "",
        "",
        "",
        "",
        False,
    )
    transitioned_to, handoff_to, fork_results = cast(
        tuple[str | None, str | None, list[ForkChildResult] | None],
        (None, None, None),
    )
    # A lifecycle action can break the loop on its FIRST pass — a raw pause
    # continuation restored without ``resume_after_pause`` enters with its
    # stall counter one below the stuck-in-stage cap
    # (``_save_pause_continuation`` decremented before snapshotting) and
    # the first pass's own increments reach it, so the cap pauses before
    # any iteration body assigns the model. Seed the
    # effective model from the pre-gate resolution so
    # ``_finalize_turn_result`` always receives a defined model (each loop
    # pass overwrites it; the 2026-10-12 18:00 incident: an unbound
    # ``effective_model_def`` crashed every resume attempt of a paused turn).
    effective_model_def = model_def
    # ── Unified turn lifecycle ───────────────────────────────────────────
    # ``_yielded`` is set True when the loop breaks via a forced or
    # model-emitted ``YieldAction``. The thread entry records it for
    # durable resume via ``/resume``.
    # total_tool_calls, iteration, and per-model usage live on _state
    # (initialized to 0/empty by _TurnState).
    # Cumulative set of intents satisfied by every mode entered during this
    # turn (the entry mode + each handoff target). This prevents a sequential
    # chain from re-suggesting a step that already ran: after default → search
    # → coding, "research" was satisfied by search even though coding's own
    # ``satisfies_intents`` is only ["coding"]. Without this accumulator the
    # post-coding hint would re-detect "research" from the original query text
    # and re-suggest search — an infinite loop. The accumulator is the turn's
    # memory of which chain steps have already completed.
    _loop_setup = _prepare_turn_loop(
        state=_state,
        mode_id=mode_id,
        mode_config=mode_config,
        hooks=hooks,
        turn_budget=turn_budget,
        turn_start_mono=turn_start_mono,
        preferred_model_id=preferred_model_id,
        resolve_model=resolve_model,
        model_def=model_def,
        query=query,
        record_model_usage_fn=_record_model_usage_fn,
        budget_forces_final_fn=_budget_forces_final_fn,
        pregate_iteration1_model=_pregate_iteration1_model,
        pregate_decision=_pregate_decision,
        resolve_iteration_model_fn=_resolve_iteration_model_fn,
        log=_log,
        continuation=continuation,
    )
    # Per-step iteration sub-budget counters. Reset to 0 here (the entry
    # mode is step 1; the first loop increment moves them to 1) and reset
    # again on every successful ``transition_stage`` handoff so each step
    # in a chained workflow gets its own budget (Phase 3). When no
    # ``WorkflowPosition`` is wired these are unused — the global
    # ``max_tool_iterations`` alone governs the loop.

    # ``required_capabilities`` and ``_state.required_capabilities`` were
    # initialized before the pre-gate router escalation (above). The
    # router-relevant ``_state.effective_model`` was seeded there with the
    # router-resolved iteration-1 model so subsequent iterations observe
    # the correct preceding-model metadata.
    (
        _record_model_usage,
        _budget_forces_final,
        _resolve_iteration_model,
    ) = (
        _loop_setup.record_model_usage,
        _loop_setup.budget_forces_final,
        _loop_setup.resolve_iteration_model,
    )

    # ── Unified turn lifecycle: pending yield ───────────────────────────
    # When the harness forces a yield (stuck-in-stage cap, iteration cap, or
    # recovery stall), it sets ``_pending_yield``. The loop checks this after
    # the model produces its next completion: if set, the loop breaks with the
    # yield's question as the turn's content and stamps
    # ``yielded=True on the thread entry``. This makes "ask"
    # distinguishable from "done" (the 2026-07-30 bug: both were "no tool
    # calls"). ``None`` means no forced yield is pending; the model works
    # normally.
    # Operator-exit discriminator (Phase: pause/stop/terminate). Set when the
    # resolver produced a ``PauseAction`` / ``StopAction`` / ``TerminateAction``
    # (operator signal OR a cap path that degrades to one). The transport
    # reads ``TurnResult.operator_exit`` to decide whether to return the
    # prompt. ``""`` means not an operator exit.
    # Cap-pause reason: when the stuck-in-stage cap (NOT an operator signal)
    # produces a ``PauseAction``, its reason is saved here so the post-loop
    # code can surface a diagnostic instead of a silent empty response. An
    # operator-initiated pause leaves this empty — only the cap path sets it.
    _pending_yield, _pending_operator_exit, _cap_pause_reason = cast(
        tuple[YieldAction | None, Literal["", "paused", "stopped", "terminated"], str],
        (None, "", ""),
    )

    suspend_dispatch = partial(
        _save_dispatch_continuation,
        capture=state_capture,
        state=_state,
        identity=hooks.identity,
        query=query,
        segments=_sys_segments,
        preferred_model_id=preferred_model_id,
        max_iterations=max_tool_iterations,
        per_step_max_iterations=per_step_max_iterations,
        per_step_max_tool_calls=per_step_max_tool_calls,
        turn_budget=turn_budget,
        execution_policy=execution_policy,
        suppress_routing_hint=suppress_routing_hint,
        delegate_depth=delegate_depth,
        mode_instruction=mode_instruction,
        stalled_guidance=_stalled_write_guidance,
        previous=continuation,
        turn_start_mono=turn_start_mono,
    )

    # Resume seeding: the mode surface lives on ``_state``. The yield pair
    # is deliberately reset — the pause consumed the pending yield, and a
    # resumed turn starts un-yielded (the pre-F4 pack site seeded
    # ``pending_yield=None, yielded=False``; that behavior is preserved).
    _state.active_mode_id = mode_id
    _state.mode_config = mode_config
    _state.ctx = ctx
    _state.tool_schemas = tool_schemas
    _state.capability_manifest = capability_manifest
    _state.routing_hint = routing_hint
    _state.chain_advance_guidance = _chain_advance_guidance
    _state.pending_yield = None
    _state.pre_handoff_text = continuation.pre_handoff_text if continuation else _pre_handoff_text
    _state.yielded = False
    await _dispatch_turn_tool_calls(
        tool_calls=continuation.pending_calls if continuation else [],
        synthesized_forced=False,
        state=_state,
        effective_model_def=effective_model_def,
        hooks=hooks,
        pool=pool,
        ledger=ledger,
        execution_policy=execution_policy,
        turn_budget=turn_budget,
        operation_catalog=operation_catalog,
        tool_catalog=tool_catalog,
        query=query,
        messages=messages,
        routing_ctx=_routing_ctx,
        preferred_model_id=preferred_model_id,
        suppress_routing_hint=suppress_routing_hint,
        yield_policy_override=_yield_policy_override,
        hint_override_limit=_hint_override_limit,
        max_handoffs_per_turn=_max_handoffs_per_turn,
        max_tool_iterations=max_tool_iterations,
        assemble_system=assemble_system,
        assemble_user=assemble_user,
        build_entry_ctx=_build_entry_ctx,
        sys_segments=_sys_segments,
        emit_stage=_emit_stage,
        exec_op=exec_op,
        log=_log,
        continuation=continuation,
        suspend=suspend_dispatch,
    )
    # The dispatch path updated ``_state`` in place; the loop's remaining
    # locals re-sync from it. ``handoff_to`` / ``transitioned_to`` / ``content``
    # were already written through to ``_state`` by the interceptors.
    mode_id = _state.active_mode_id
    mode_config = _state.mode_config
    ctx = _state.ctx
    tool_schemas = _state.tool_schemas
    capability_manifest = _state.capability_manifest
    routing_hint = _state.routing_hint
    _chain_advance_guidance = _state.chain_advance_guidance
    _pending_yield = _state.pending_yield
    handoff_to = _state.handoff_to
    transitioned_to = _state.transitioned_to
    content = _state.content
    _pre_handoff_text = _state.pre_handoff_text
    _yielded = _state.yielded

    # Decision point 1 (F8): the while-precondition, as one ordered pure
    # function. ``ContinueIteration`` = proceed with the iteration;
    # ``StopLoop`` = leave the loop before it starts. The full six-point
    # guard sequence is documented in ``_next_loop_action`` and pinned by
    # ``test_loop_control_ordering.py``.
    while isinstance(
        _next_loop_action(
            state=_state,
            max_tool_iterations=max_tool_iterations,
            max_handoffs_per_turn=_max_handoffs_per_turn,
        ),
        _ContinueIteration,
    ):
        _state.iteration += 1
        _state.step_iteration += 1

        # ── Unified turn lifecycle: resolver-driven decisions ──────────
        # The resolver-input assembly, operator-signal poll, resolver call,
        # and turn-decision telemetry live in
        # ``_resolve_iteration_lifecycle``. The action application stays
        # here (it owns loop control).
        _turns_in_stage, _lifecycle_action = await _resolve_iteration_lifecycle(
            state=_state,
            hooks=hooks,
            mode_id=mode_id,
            mode_config=mode_config,
            yield_policy_override=_yield_policy_override,
            max_tool_iterations=max_tool_iterations,
            per_step_max_iterations=per_step_max_iterations,
            per_step_max_tool_calls=per_step_max_tool_calls,
            max_handoffs_per_turn=_max_handoffs_per_turn,
            budget_forces_final=_budget_forces_final,
            pending_yield=_pending_yield,
            emit_stage=_emit_stage,
            log=_log,
        )

        # ── Apply the lifecycle action ───────────────────────────────
        # The resolver returns a tagged union; the application lives in
        # ``_apply_lifecycle_action`` (the single application point that
        # replaces the ~10 scattered in-loop guards).

        effective_tools: list[dict[str, Any]] | None = None
        (
            _lifecycle_break,
            content,
            _pending_operator_exit,
            _cap_pause_reason,
            _pending_yield,
            lifecycle_strip_tools,
        ) = _apply_iteration_lifecycle_action(
            state=_state,
            mode_id=mode_id,
            max_handoffs_per_turn=_max_handoffs_per_turn,
            lifecycle_action=_lifecycle_action,
            content=content,
            pending_operator_exit=_pending_operator_exit,
            cap_pause_reason=_cap_pause_reason,
            pending_yield=_pending_yield,
            log=_log,
        )
        if _lifecycle_break:
            # Sync the loop's current values into ``_state`` before the
            # pause snapshot — the continuation reads the mode surface from
            # ``_state``. The yield pair is deliberately reset: the pause
            # consumed the pending yield (pre-F4 behavior preserved).
            _state.active_mode_id = mode_id
            _state.mode_config = mode_config
            _state.ctx = ctx
            _state.tool_schemas = tool_schemas
            _state.capability_manifest = capability_manifest
            _state.routing_hint = routing_hint
            _state.chain_advance_guidance = _chain_advance_guidance
            _state.pending_yield = None
            _state.handoff_to = handoff_to
            _state.transitioned_to = transitioned_to
            _state.content = content
            _state.pre_handoff_text = _pre_handoff_text
            _state.yielded = False
            _save_pause_continuation(
                suspend_dispatch,
                state=_state,
                operator_exit=_pending_operator_exit,
                cap_pause_reason=_cap_pause_reason,
            )
            break

        # Nudges use the central briefing helper after complete tool batches.

        _midpoint_nudge_text, _read_loop_nudge_text = _per_iteration_nudges(
            state=_state,
            mode_id=mode_id,
            max_tool_iterations=max_tool_iterations,
            turns_in_stage=_turns_in_stage,
            pending_yield=_pending_yield,
            log=_log,
            max_turn_tool_calls=turn_budget.max_tool_calls if turn_budget is not None else 0,
        )

        # Determine effective_tools from the budget/yield state. ``strip_tools``
        # is the computed value from ``_apply_lifecycle_action`` (FinishAction
        # that strips, forced yield) — consumed, not re-derived: the previous
        # ``elif not isinstance(_lifecycle_action, _FinishAction)`` re-derivation
        # was dead code (every FinishAction breaks the loop above, so the guard
        # could never change the outcome).
        if _pending_yield is not None or lifecycle_strip_tools:
            effective_tools = None
        else:
            effective_tools = tool_schemas or None

        # Derive budget_exhausted for the budget-briefing block below.
        budget_exhausted = _pending_yield is not None

        # ── Per-iteration budget briefing ───────────────────────────
        # ── Per-iteration guidance (Phase 7: one control channel) ─────
        # Both live in ``_inject_iteration_briefing`` (guidance-line
        # collection and the keyed briefing-segment replacement).
        _stalled_write_guidance = _inject_iteration_briefing(
            state=_state,
            mode_id=mode_id,
            max_tool_iterations=max_tool_iterations,
            per_step_max_iterations=per_step_max_iterations,
            per_step_max_tool_calls=per_step_max_tool_calls,
            tool_schemas=tool_schemas,
            operation_catalog=operation_catalog,
            tool_catalog=tool_catalog,
            execution_policy=execution_policy,
            budget_exhausted=budget_exhausted,
            lifecycle_action=_lifecycle_action,
            midpoint_nudge_text=_midpoint_nudge_text,
            read_loop_nudge_text=_read_loop_nudge_text,
            chain_advance_guidance=_chain_advance_guidance,
            stalled_write_guidance=_stalled_write_guidance,
            sys_segments=_sys_segments,
            messages=messages,
        )

        effective_model_def = _resolve_iteration_model(_state.iteration)
        if _state.intra_turn_compaction.enabled and not _compaction_diag_emitted:
            _compaction_diag_emitted = True
            log_compaction_diagnostics(
                state=_state,
                model_def=effective_model_def,
                mode_id=mode_id,
                log=_log,
            )
        if _state.intra_turn_compaction.enabled:
            # Pre-request: compact before paying for the call. The anchor
            # plus appended tool bytes covers fresh results and a resumed
            # (paused-turn) array whose cache prefix is already cold.
            maybe_run_soft_epoch(
                state=_state,
                hooks=hooks,
                messages=messages,
                model_def=effective_model_def,
                tools=effective_tools,
                max_tokens=(
                    _state.request_context_budget.completion_tokens
                    if _state.request_context_budget is not None
                    else 0
                ),
                mode_id=mode_id,
                prompt_cache_key=_prompt_cache_key(hooks),
                log=_log,
            )
        # ── Router terminal actions ──────────────────────────────────
        # When the model router returns a ``finish`` or ``transition_to``
        # action, the turn loop forces a final no-tools completion instead
        # of continuing the tool loop. ``finish`` strips tools immediately;
        # ``transition_to`` first moves the active workflow to the named
        # terminal stage (validated against the workflow's allowed
        # transitions), then strips tools so the model produces the stage's
        # closing summary. Both reuse the existing budget-finalization path
        # (tools=None → model must respond with text).
        _log.debug(
            "resolver action: type=%s mode=%s iteration=%d",
            type(_lifecycle_action).__name__,
            mode_id,
            _state.iteration,
        )
        _router_decision = _state.pending_router_decision
        effective_tools, transitioned_to = _apply_router_terminal_action(
            state=_state,
            router_decision=_router_decision,
            effective_tools=effective_tools,
            transitioned_to=transitioned_to,
            log=_log,
        )

        # ── Kernel-driven planned handoff synthesis ───────────────────
        # ── Provider-gateway dispatch (single live completion path) ──
        # Both live in ``_model_completion_for_iteration`` (planned-handoff
        # synthesis short-circuits the model call; otherwise the gateway
        # completes, with streaming and truncation rescues).
        completion = await _iteration_completion_or_expiry(
            state=_state,
            hooks=hooks,
            mode_id=mode_id,
            query=query,
            max_tool_iterations=max_tool_iterations,
            messages=messages,
            effective_model_def=effective_model_def,
            effective_tools=effective_tools,
            sys_segments=_sys_segments,
            mode_budget_tokens=int(getattr(mode_config, "completion_budget_tokens", 0) or 0),
            emit_stage=_emit_stage,
            log=_log,
            tools_offered_this_turn=bool(tool_schemas),
            turn_budget=turn_budget,
            turn_start_mono=turn_start_mono,
        )
        if completion is None:
            # Wall budget expired mid-call; the while condition also reads
            # the flag, but the dispatch path below needs a completion.
            break
        _iteration_record = await _record_iteration_completion(
            state=_state,
            hooks=hooks,
            mode_id=mode_id,
            max_tool_iterations=max_tool_iterations,
            messages=messages,
            completion=completion,
            effective_model_def=effective_model_def,
            record_model_usage=_record_model_usage,
            emit_stage=_emit_stage,
            # The identity of the call whose usage this completion reports.
            # One iteration can make several calls (the streaming tool-call
            # fallback, the truncation rescues), and the LAST recorded call
            # is the one that produced this completion's spend. Reading the
            # identity here - right after the call - is what keeps the row
            # from naming a call that did not issue it.
            call_id=_state.current_call_id,
            attempt=_state.current_call_attempt,
            request_ref=_state.current_call_ref or None,
        )
        _state.intra_turn_compaction_estimator.observe_request_tokens(
            _state.request_context_budget.input_tokens
            if _state.request_context_budget is not None
            else 0
        )
        if _state.intra_turn_compaction.enabled:
            maybe_run_supersession_epoch(
                state=_state,
                hooks=hooks,
                messages=messages,
                log=_log,
                model_def=effective_model_def,
            )
        if _state.intra_turn_compaction.finish_now and effective_tools is not None:
            effective_tools = None
            _log.warning(
                "intra-turn compaction: stripping tools for a clean finish "
                "(tripped=%s, estimate=%d)",
                _state.truncation_tripped,
                _state.intra_turn_compaction_estimator.estimate(),
            )
        assistant_msg = _iteration_record["assistant_msg"]
        tool_calls = _iteration_record["tool_calls"]

        # Initialize before the tool-calls branch: the dispatch path
        # (real tool calls) reaches the synthesized-call required-params
        # guard below and reads ``_synthesized_forced``. When the model
        # returns its own calls, this stays ``False`` — no synth happened.
        # When the empty-completion path synthesizes a forced call, the
        # branch below flips it to ``True``. Without this default the
        # dispatch path raises ``UnboundLocalError`` on a real-tool-call
        # iteration (2026-08-27 planner transition turn).
        _empty_completion = await _resolve_empty_completion_for_dispatch(
            hooks=hooks,
            tool_calls=tool_calls,
            synthesized_forced=False,
            yielded=_yielded,
            state=_state,
            mode_id=mode_id,
            query=query,
            completion=completion,
            assistant_msg=assistant_msg,
            pre_handoff_text=_pre_handoff_text,
            pending_yield=_pending_yield,
            content=content,
            content_source=_content_source,
            turn_reasoning_text=_turn_reasoning_text,
            stalled_write_guidance=_stalled_write_guidance,
            budget_forces_final=_budget_forces_final,
            mode_config=mode_config,
            operation_catalog=operation_catalog,
            tool_catalog=tool_catalog,
            turns_in_stage=_turns_in_stage,
            max_tool_iterations=max_tool_iterations,
            yield_policy_override=_yield_policy_override,
            log=_log,
        )
        (
            tool_calls,
            _synthesized_forced,
            _pre_handoff_text,
            content,
            _content_source,
            _turn_reasoning_text,
            _yielded,
            _stalled_write_guidance,
        ) = (
            _empty_completion.tool_calls,
            _empty_completion.synthesized_forced,
            _empty_completion.pre_handoff_text,
            _empty_completion.content,
            _empty_completion.content_source,
            _empty_completion.turn_reasoning_text,
            _empty_completion.yielded,
            _empty_completion.stalled_write_guidance,
        )
        if isinstance(_empty_completion.action, _BreakIteration):
            break
        if isinstance(_empty_completion.action, _ContinueIteration):
            continue

        _repeat_action = _guard_repeated_tool_batch(
            state=_state,
            tool_calls=tool_calls,
            synthesized_forced=_synthesized_forced,
            messages=messages,
            log=_log,
        )
        if isinstance(_repeat_action, _StopLoop):
            break
        if isinstance(_repeat_action, _RefuseToolBatch):
            continue

        # Sync the loop's current values into ``_state`` before dispatch —
        # the dispatch path (and its interceptors) read and write the mode
        # surface in place on ``_state``. All 13 values sync, field-for-field
        # with the pre-F4 pack: content/handoff_to/transitioned_to are
        # updated by helpers between the last re-sync and here (the
        # empty-completion resolver, the router terminal action) without
        # writing state, and the interceptors must see the current values.
        _state.active_mode_id = mode_id
        _state.mode_config = mode_config
        _state.ctx = ctx
        _state.tool_schemas = tool_schemas
        _state.capability_manifest = capability_manifest
        _state.routing_hint = routing_hint
        _state.chain_advance_guidance = _chain_advance_guidance
        _state.pending_yield = _pending_yield
        _state.handoff_to = handoff_to
        _state.transitioned_to = transitioned_to
        _state.content = content
        _state.pre_handoff_text = _pre_handoff_text
        _state.yielded = _yielded
        tools_dispatched = await _dispatch_turn_tool_calls(
            tool_calls=tool_calls,
            synthesized_forced=_synthesized_forced,
            state=_state,
            effective_model_def=effective_model_def,
            hooks=hooks,
            pool=pool,
            ledger=ledger,
            execution_policy=execution_policy,
            turn_budget=turn_budget,
            operation_catalog=operation_catalog,
            tool_catalog=tool_catalog,
            query=query,
            messages=messages,
            routing_ctx=_routing_ctx,
            preferred_model_id=preferred_model_id,
            suppress_routing_hint=suppress_routing_hint,
            yield_policy_override=_yield_policy_override,
            hint_override_limit=_hint_override_limit,
            max_handoffs_per_turn=_max_handoffs_per_turn,
            max_tool_iterations=max_tool_iterations,
            assemble_system=assemble_system,
            assemble_user=assemble_user,
            build_entry_ctx=_build_entry_ctx,
            sys_segments=_sys_segments,
            emit_stage=_emit_stage,
            exec_op=exec_op,
            log=_log,
            suspend=suspend_dispatch,
        )
        # The dispatch path updated ``_state`` in place; re-sync the loop's
        # locals from it (the interceptors already wrote content/handoff_to/
        # transitioned_to through to ``_state``).
        mode_id = _state.active_mode_id
        mode_config = _state.mode_config
        ctx = _state.ctx
        tool_schemas = _state.tool_schemas
        capability_manifest = _state.capability_manifest
        routing_hint = _state.routing_hint
        _chain_advance_guidance = _state.chain_advance_guidance
        _pending_yield = _state.pending_yield
        handoff_to = _state.handoff_to
        transitioned_to = _state.transitioned_to
        content = _state.content
        _pre_handoff_text = _state.pre_handoff_text
        _yielded = _state.yielded

        # ── Hard-failure / loop-guard while-break ──────────────────────
        # The handoff, fork, and max-hops guards above set ``content`` and
        # ``break`` out of the inner ``for tool_call in tool_calls:`` loop.
        # But ``tools_dispatched`` is True (a tool was dispatched), so the
        # ``if not tools_dispatched: break`` below would NOT break the
        # outer ``while`` loop — the model would get another completion and
        # could drift / hallucinate. These guards set a terminal-failure
        # flag on ``_state``; honor it here by breaking the ``while`` so
        # the deterministic failure ``content`` reaches the output guard.
        (
            _dispatch_loop_action,
            content,
            _content_source,
            _turn_reasoning_text,
        ) = _resolve_dispatch_loop_action(
            state=_state,
            max_handoffs_per_turn=_max_handoffs_per_turn,
            tools_dispatched=tools_dispatched,
            completion=completion,
            mode_id=mode_id,
            max_tool_iterations=max_tool_iterations,
            content=content,
            content_source=_content_source,
            turn_reasoning_text=_turn_reasoning_text,
            log=_log,
        )
        if isinstance(_dispatch_loop_action, _BreakIteration):
            break

    return await _finalize_turn_result(
        state=_state,
        hooks=hooks,
        mode_id=mode_id,
        query=query,
        mode_config=mode_config,
        mode_instruction=mode_instruction,
        content=content,
        content_source=_content_source,
        turn_reasoning_text=_turn_reasoning_text,
        yielded=_yielded,
        pending_yield=_pending_yield,
        pending_operator_exit=_pending_operator_exit,
        cap_pause_reason=_cap_pause_reason,
        handoff_to=handoff_to,
        transitioned_to=transitioned_to,
        routing_hint=routing_hint,
        messages=messages,
        effective_model_def=effective_model_def,
        complete=complete,
        record_model_usage=_record_model_usage,
        yield_policy_override=_yield_policy_override,
        max_tool_iterations=max_tool_iterations,
        sys_segments=_sys_segments,
        assemble_system=assemble_system,
        on_complete=on_complete,
        slice_outcomes=slice_outcomes,
        pre_handoff_text=_pre_handoff_text,
        fork_results=fork_results,
        log=_log,
        turn_budget=turn_budget,
        turn_start_mono=turn_start_mono,
    )
