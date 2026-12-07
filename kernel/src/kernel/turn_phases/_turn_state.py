"""Mutable turn-state container and closure-free helpers for ``_run_turn_inner``.

This module owns the per-turn mutable state that was previously captured by
nested closures inside ``kernel.turn_runner._run_turn_inner``.  The five
closures (``_emit_stage``, ``_mcp_tool_executor``, ``_record_model_usage``,
``_budget_forces_final``, ``_resolve_iteration_model``) have been promoted to
module-level functions that accept the state explicitly as a ``_TurnState``
dataclass.  This makes them independently testable and eliminates the closure
capture of mutable parent state.

DESIGN — explicit state passing, not global:
    ``_TurnState`` is instantiated once per turn and threaded through every
    helper call.  No module-level mutable singletons.  The turn runner
    mutates fields on the instance (e.g. ``state.total_tool_calls += 1``) and
    reads them back in the loop.  The state object is never shared across
    turns or across concurrent fork children.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from kernel.history import HistoryLedger
from kernel.models import (
    EffectReceipt,
    ForkChildResult,
    OperationResult,
    ToolResult,
    YieldAction,
)
from kernel.provider_contracts import RequestContextBudget
from kernel.seams.protocols import RouterModelRef
from kernel.tools.registry import execute_tool
from kernel.turn_phases import _token_accounting
from kernel.turn_phases._compaction import IntraTurnCompactionState, LiveArrayEstimator
from kernel.workflow_position import WorkflowPosition, WorkflowStep

if TYPE_CHECKING:
    from kernel.models import TurnBudget
    from kernel.tools.mcp_client import MCPToolPool

logger = logging.getLogger(__name__)


@dataclass
class ForcedAction:
    """A deterministic routing decision the kernel will execute itself if
    the model refuses to.

    One enforcer for both shapes (Phase 5): a fan-out (``kind == "fork"``,
    several targets, expected tool ``fork``) or a single handoff
    (``kind == "transition"``, one target, expected tool
    ``transition_stage``). The dispatch loop increments
    ``non_compliant_dispatches`` once for each model completion whose tool
    batch lacks ``expected_tool``; at ``forced_action_non_compliant_cap`` the
    kernel synthesizes the call itself. The kind is *derived* from the target
    list — ``targets`` is the only state.
    """

    targets: list[str]
    non_compliant_dispatches: int = 0

    @property
    def kind(self) -> str:
        """``"fork"`` for a multi-target fan-out, else ``"transition"``."""
        return "fork" if len(self.targets) > 1 else "transition"

    @property
    def expected_tool(self) -> str:
        """The tool the model is expected to call for this routing shape."""
        return "fork" if self.kind == "fork" else "transition_stage"

    @property
    def target_csv(self) -> str:
        """The targets as a comma-joined string (fork payload building)."""
        return ",".join(self.targets)


@dataclass
class _TurnState:
    """Mutable per-turn counters and accumulators.

    Instantiated once at the top of ``_run_turn_inner`` and threaded through
    every helper call.  Fields are intentionally mutable (no ``frozen=True``)
    — the turn loop updates them in place.
    """

    # ── Token / usage accumulators ───────────────────────────────────
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cached_tokens: int = 0
    total_reasoning_tokens: int = 0
    #: Provider-reported prompt-cache *creation/population* tokens (Anthropic).
    total_cache_creation_tokens: int = 0
    total_duration_ms: float = 0.0
    total_latency_ms: int = 0
    #: Sum of every per-call counter a routing proxy declared on its response
    #: headers (e.g. compression ``tokens_saved``), keyed by the pack's own
    #: field names. Empty when no proxy is in the path. The harness sums
    #: without interpreting, so a pack can add a counter with a manifest edit.
    total_proxy_telemetry: dict[str, int] = field(default_factory=dict)
    total_tool_calls: int = 0
    per_model_usage: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_mode_usage: dict[str, dict[str, Any]] = field(default_factory=dict)

    # ── Budget caps (stamped on every emitted stage payload) ───────────
    # Set once at turn start from ``kernel.config.Settings`` and
    # ``TurnBudget``. The transport reads them to render graphical
    # counters (pip rows, sparklines) against the correct denominator.
    # 0 means "unlimited" (``TurnBudget`` convention); the transport
    # falls back to a saturating counter in that case.
    max_iterations: int = 0
    """Global per-turn iteration cap (``max_tool_iterations``). 0 = unlimited."""
    max_tool_calls: int = 0
    """Per-turn tool-call cap (``TurnBudget.max_tool_calls``). 0 = unlimited."""
    max_handoffs: int = 0
    """Per-turn mode-handoff cap (``max_handoffs_per_turn``). 0 = unlimited."""
    capability_limit_hit: bool = False

    # ── Router-relevant state ────────────────────────────────────────
    # The mode the turn is currently in — the entry mode until a
    # mid-turn handoff updates it. The per-iteration ``RouterRequest``
    # (``route.mode_id``, documented as "the active mode id") and the
    # per-mode usage attribution (``record_model_usage``'s "the mode
    # that actually ran the completion" contract) read this instead of
    # a loop-setup-captured local, which stays frozen at the entry mode
    # across a handoff (the 2026-10-08 staleness family).
    active_mode_id: str = ""
    last_tool_result_text: str | None = None
    # The last in-process ``OperationResult`` dispatched this turn, or
    # ``None`` when the last dispatch was an MCP tool or a low-level
    # pack tool. The cap-pause diagnostic reads ``extra`` for structured
    # context (e.g. continuation attempt counts, truncation reason) so
    # the user sees *why* an operation kept failing, not just *that* the
    # turn paused. Only set for the in-process operation dispatch branch.
    last_operation_result: OperationResult | None = None
    # Count of tools that have returned a result this turn. Drives
    # ``RouterRequest.has_tool_result`` so router rules see turn-level
    # "any tool returned" state rather than just the last result text
    # (which may be empty even when earlier tools returned results).
    tool_results_received: int = 0
    required_capabilities: tuple[str, ...] = ()
    # The active mode's re-resolved model definition. ``None`` until a
    # mid-turn handoff re-resolves the per-mode pin for the mode the turn
    # is now in (``mode_models[target]`` → ``mode_models[default]``, via
    # the host's ``resolve_model`` seam). The per-iteration model
    # resolution closure prefers this over the loop-setup-captured entry
    # model so post-handoff iterations run on the mode the turn is
    # actually in (the 2026-10-08 incident: a default→coding_execute
    # handoff kept running the default mode's model, which then
    # reasoning-looped; the manifest's per-mode pin only took effect when
    # the turn was *entered* in that mode).
    mode_model_def: Any = None
    # Metadata of the model effective in the preceding iteration. Set after
    # the first completion; on iteration 1 the router receives the static
    # preferred model via RouterRequest.effective_model.
    effective_model: Any = None
    # When the router returns a terminal action (finish / transition_to),
    # resolve_iteration_model stores it here so the turn loop can act on
    # it after the model-selection path. Cleared at the start of each
    # iteration.
    pending_router_decision: Any = None

    # ── Content / outcome accumulators ───────────────────────────────
    content: str = ""
    transitioned_to: str | None = None
    handoff_to: str | None = None
    fork_results: list[ForkChildResult] | None = None
    workflow_terminated: bool = False
    iteration: int = 0
    # ── Per-step iteration sub-budget ────────────────────────────────
    # Iterations and tool calls consumed by the *current* workflow step
    # only, reset to 0 on every successful ``transition_stage`` (the same
    # site as the durable instance advancement). The global ``iteration``
    # counter is NOT reset on handoffs — it bounds the whole turn — but
    # ``step_iteration`` bounds a single step so a long chained workflow
    # (default→plan→search→ponder→coding→markdown) does not starve its
    # final step on the shared ``max_tool_iterations`` budget. When the
    # per-step cap binds before the global cap, the kernel synthesizes a
    # handoff to the next remaining step instead of running the generic
    # empty-content final completion (see Phase 3 of the durable-workflow
    # plan, 2026-07-29). When no ``WorkflowInstance`` is wired, these
    # counters are unused and the global cap alone governs the loop.
    step_iteration: int = 0
    """Model-completion iterations consumed by the current workflow step.
    Reset to 0 on every ``transition_stage``; bounded by
    ``per_step_max_iterations`` from ``kernel.config.Settings``."""
    step_tool_calls: int = 0
    """Tool calls dispatched during the current workflow step. Reset to 0
    on every ``transition_stage``; bounded by ``per_step_max_tool_calls``
    as a secondary guard against a model stuck in a tool-calling rut."""
    stage_checkpoint_step: str = ""
    """Workflow-step id the soft pre-exhaustion checkpoint was issued for.
    Empty until the lifecycle resolver fires the checkpoint; the turn loop
    records the step id here (via the view's issuance fields) so the
    directive fires at most once per step. Reset to "" on every genuine
    ``transition_stage`` — the same site as ``step_iteration`` — never on
    model prose acknowledging the checkpoint."""
    stage_checkpoint_kind: str = ""
    """Which per-step budget tripped the checkpoint (``iteration`` or
    ``tool_calls``), carried for the lifecycle briefing and diagnostics."""
    call_ledger_counts: dict[str, int] = field(default_factory=dict)
    """Snapshot of the per-target ``CallLedger.counts`` for the budget
    briefing. Synced from the ledger after each ``ledger.record`` so the
    per-iteration budget briefing can report per-target remaining calls
    without holding a reference to the ledger itself."""
    wall_budget_expired: bool = False
    """Set when the turn's wall budget killed an in-flight model call
    (``_iteration_completion_or_expiry``). The loop condition reads it to
    break to finalization, which maps the receipts earlier iterations
    captured to an honest partial-work result (the 2026-10-21 delegate
    incident)."""
    stream_stalled: bool = False
    """Set when the provider stream went silent past
    ``stream_idle_timeout_s`` mid-iteration (``StreamIdleTimeout`` caught
    by ``_iteration_completion_or_expiry``). Distinct from
    ``wall_budget_expired`` so finalization can name the real cause: a
    hung upstream instead of an armed turn budget. The loop condition
    breaks to finalization, which surfaces the partial-work diagnostic
    instead of the error escaping and the whole turn being discarded (the
    2026-10-26 14:20 incident: 57 iterations of receipts erased because
    the RuntimeError passed through to the host's generic handler)."""
    stream_stall_detail: str = ""
    """The ``StreamIdleTimeout`` message (window seconds), carried so the
    finalization diagnostic can state how long the provider was silent."""
    provider_quota_exhausted: bool = False
    """Set when the provider rejected the iteration's model call with an
    HTTP 429 quota/rate failure (``ProviderGatewayError`` caught by
    ``_iteration_completion_or_expiry``). Same graceful-finalize family as
    ``stream_stalled``: the loop breaks to finalization, which surfaces the
    partial-work diagnostic instead of the error escaping and the whole
    turn being discarded (the 2026-10-31 00:48 incident: a session-quota
    429 escaped ``run_turn``, the turn failed whole, and the receipts
    evaporated). Quota failures are not retried in-turn — the provider
    already retried (429 is in ``_TRANSIENT_STATUS_CODES``), and a session
    quota stays exhausted for the rest of the turn."""
    provider_quota_detail: str = ""
    """The ``ProviderGatewayError`` message (provider, model, quota text),
    carried so the finalization diagnostic can state which provider refused
    and why."""

    # ── Chain routing accumulator ────────────────────────────────────
    chain_satisfied: set[str] = field(default_factory=set)
    turn_plan_position: WorkflowPosition | None = None
    """Plan declared by a routing entry op during this turn. The host's
    ``workflow_position`` view is derived from the thread at turn start, so
    a mid-turn plan is invisible to it until the turn is written; the kernel
    keeps the plan here (advancing ``current_step_id`` on each handoff to a
    planned step) so handoff context and post-handoff hints follow the
    declared plan instead of re-deriving extra steps from the intent gap."""

    # ── Deferred ad-hoc workflow-instance steps ───────────────────────
    # Compiled at turn start from the routing hint's multi-step chain,
    # but NOT persisted until the first successful ``transition_stage``
    # handoff. Deferring persistence makes ad-hoc instance creation
    # transactional with the first real handoff: if the turn fails
    # before any handoff succeeds (router TypeError, fork NameError,
    # entry-op failure, user Ctrl+C), the steps die with ``_state`` and
    # no zombie ``WorkflowInstance`` is left in the durable store to
    # hijack the next turn (the 2026-08-06 incident: a failed fork at
    # 17:58 persisted an instance that drove every subsequent turn's
    # "plan-driven next step" against the user's actual intent). The
    # 2026-08-01 yield→resume fix is preserved because a yield happens
    # mid-turn, after at least one handoff has already persisted the
    # instance. Empty tuple when no ad-hoc chain was compiled or after
    # the deferred persist has fired.
    pending_adhoc_steps: tuple[WorkflowStep, ...] = field(default_factory=tuple)

    # ── Hard-failure / loop-guard state ───────────────────────────────
    entry_failed: bool = False
    """True when an entry operation for a handoff target failed this turn
    (e.g. ``web_search`` returned no content). Once set, the turn must not
    continue in the data-less target mode — the model would drift into an
    action mode and hallucinate a solution (the 2026-07-25 ``crew/``
    incident). The handoff handler sets this and breaks the loop with a
    deterministic user-facing failure instead of ``continue``-ing."""
    entry_failed_mode: str = ""
    """The mode_id whose entry operation failed, for the user-facing
    failure message (e.g. ``"search"``)."""
    entry_failed_reason: str = ""
    """Short human-readable failure reason from the caught exception,
    surfaced to the user alongside the mode name."""
    handoff_count: int = 0
    """Number of mid-turn mode handoffs executed this turn. Bounded by
    ``max_handoffs_per_turn`` (``kernel.config.Settings``) as a hard
    backstop against routing-hint loops that the ``chain_satisfied``
    accumulator fails to break (e.g. when a pack omits
    ``routing_intent_tags`` or ``_detect_query_intents`` over-detects)."""
    departed_modes: list[str] = field(default_factory=list)
    """The departing mode of every executed mid-turn handoff, in order.
    Surfaced on ``TurnResult.departed_modes`` for the workflow view."""
    last_tool_batch_signature: str = ""
    """Canonical signature (tool names + arguments) of the previous
    model-issued tool-call batch, for the identical-batch breaker."""
    identical_tool_batch_repeats: int = 0
    """How many consecutive times the model re-issued the batch recorded in
    ``last_tool_batch_signature``. Bounded by
    ``max_identical_tool_batch_repeats`` (``kernel.config.Settings``)."""
    repeated_tool_batch_tripped: bool = False
    """True once the breaker stopped the loop; the empty-content resolver
    then forces a no-tools synthesis instead of asking a yield question."""
    last_hint_text: str = ""
    """The most recently injected routing-hint text. Used by the
    duplicate-hint dedup guard: when the recomputed post-handoff hint is
    byte-identical to the previous one for >=2 consecutive handoffs, the
    injection is suppressed and the max-hops guard takes over."""
    duplicate_hint_count: int = 0
    """Consecutive count of identical routing hints. Resets to 0 on a
    distinct hint; when it reaches ``duplicate_hint_limit``
    (``kernel.config.Settings``) the hint is suppressed."""
    hint_target_history: list[str] = field(default_factory=list)
    """Ordered list of routing-hint target mode ids injected this turn
    (e.g. ``["ponder", "markdown", "ponder"]``). Used by the hint-cycle
    guard to detect A→B→A 2-cycles that the byte-identical dedup misses:
    a 2-cycle produces two *different* hint strings, so
    ``duplicate_hint_count`` never increments. When a cycle is detected
    the hint is suppressed so the ``handoff_count`` backstop fires
    immediately instead of wasting model round-trips on the oscillation."""
    pending_planned_handoff: str = ""
    """A ``target_stage_id`` produced by a planner action mode's entry
    operation (e.g. ``plan_workflow``) — either at Phase 1 (turn start) or
    during a mid-turn handoff. When set, the turn loop synthesizes a
    ``transition_stage`` tool call for this target at the top of the next
    iteration — before calling the model — so the kernel drives the next
    handoff deterministically instead of begging the model to call
    ``transition_stage`` (the 2026-07-28 stall: the model in ``plan`` mode
    read the plan result and stopped). Cleared after the synthesized
    dispatch."""
    plan_prefix: str = ""
    """The rendered plan block (``## Plan ...``) staged by the Phase-1
    planner path when the planner returned a steps array. Prepended to the
    turn's final content so the user sees the plan before the first step's
    output — the in-loop replacement for the deleted recursive call's
    ``step_result.response_text`` prepend."""
    plan_failed: bool = False
    """True when a planner action mode's entry operation returned an empty
    ``target_stage_id`` (parse failure, model error, no wiring). Once set,
    the turn loop must NOT continue routing — the post-handoff hint
    generator would re-hallucinate a target and the model would improvise
    around it (the 2026-07-30 plan→ponder→markdown bounce). The turn
    terminates with a structured recovery prompt that tells the user plan
    failed and offers concrete next steps. Distinct from ``entry_failed``
    (which covers a *non-planner* entry op raising) — a planner that
    returns cleanly with no target is not an exception, it is a routing
    dead end."""
    plan_failed_mode: str = ""
    """The mode_id whose entry planner returned no target, for the
    user-facing recovery prompt (e.g. ``"plan"``)."""
    plan_failed_reason: str = ""
    """Short human-readable failure reason from the planner's
    ``output_text`` (e.g. ``"parse failure"``), surfaced to the user
    alongside the mode name."""
    hint_override_count: int = 0
    """Number of times this turn the model called ``transition_stage`` to a
    target that *differs* from the routing hint's suggested target. When
    this reaches ``hint_override_limit`` (``kernel.config.Settings``) the
    hint layer stops injecting
    further hints for the rest of the turn — the model has demonstrated it
    has its own routing judgment, and continuing to hint is noise the model
    rationally routes around (the 2026-07-30 plan→ponder→markdown bounce:
    the hint said ``discuss`` twice, the model went to ``ponder`` twice)."""
    forced_action: ForcedAction | None = None
    """The one forced-action enforcer (Phase 5). Set whenever a routing
    hint encodes a deterministic routing decision the kernel will execute
    itself if the model refuses: a ``fork:<csv>`` target (kind ``fork``)
    or any single-handoff target — ``plan``, ``search``, ``remember`` …
    (kind ``transition``). The dispatch loop increments
    ``non_compliant_dispatches`` once per model completion whose tool batch
    omits the expected tool (``fork`` / ``transition_stage``); at
    ``forced_action_non_compliant_cap`` the kernel synthesizes the call
    itself. ``None`` when there is no pending deterministic routing
    decision. Replaces the pre-Phase-5 ``forced_fork_target`` /
    ``non_fork_tool_dispatches`` / ``forced_transition_target`` /
    ``non_transition_tool_dispatches`` quartet — two enforcers that
    differed only in tool name and target arity."""
    called_tool_names: set[str] = field(default_factory=set)
    """Names of every tool actually dispatched this turn (operations,
    pack tools, MCP tools). Used by the fork-child validator to confirm
    that an action mode's child invoked at least one of its authored
    action tools — not just read-only fetches. A child that did 4
    ``fetch_page`` calls but never called ``markdown_forge_document``
    hallucinated its success (the 2026-07-27 follow-on incident)."""
    active_refs: set[str] = field(default_factory=set)
    """Every result-object (``r<sha256>``) and thread (``t<turn>.m<idx>…``)
    reference the turn's tool outputs carried — the addresses the model
    may expand on demand. Captured at dispatch time so the standing state
    ledger can render them without re-scanning context (R3: state is not
    history). The grammar mirrors ``sdk.thread._results``; the strings are
    the cross-package ref contract."""
    effect_receipts: list[EffectReceipt] = field(default_factory=list)
    """``EffectReceipt`` instances collected at dispatch time for every
    successfully-dispatched capability. Write/external_write receipts prove
    a mode's write contract was satisfied; read/execute receipts prove real
    read-only work — the completion contract distinguishes an honest
    read-only turn from a hallucinated success by filtering the ledger on
    ``effect`` (not on emptiness). The child-turn completion contract checks
    these receipts (not tool-name heuristics) so a child that called a
    ``mode_allowlist``-admitted write operation invisible to the old
    ``authored_allowed_*``-only detector is correctly counted as having
    completed. See ``kernel.models.EffectReceipt``."""
    forced_work_tool: str = ""
    unfillable_work_tool: str = ""
    write_backstop_reminded: bool = False
    """A single action-tool id the kernel will synthesize when the model
    returns an empty completion on a plan-self-handoff iteration (the
    2026-08-15 ``no_tools`` block: the routing hint and the plan-driven
    hint both correctly go silent when the next step is the current mode,
    leaving a guidance-needing model with no directive and zero tool
    calls). Set only when the effective model declared ``needs_guidance``
    and the plan's next step mode equals the current mode. Distinct from
    ``forced_action`` (a *routing* decision with ``fork`` /
    ``transition_stage`` as the expected tool); this is a *do-the-work*
    backstop whose expected tool is a mode action tool. Cleared as soon as
    any tool is dispatched this iteration so it cannot loop."""

    # ── Sub-turn (fork / delegate child) contract state ─────────────
    # Set by the caller when this turn is a sub-turn (a fork child, or a
    # delegate child once the delegate operation lands). ``None`` for the
    # parent turn. The budget briefing uses this to emit a distinct
    # ``## Sub-Turn Contract`` block that frames the budget as a
    # write-deadline and names the action tools the child must invoke to
    # avoid a ``no_tools`` abort — the 2026-08-03 incident: a fork child
    # saw only ``iters: 49/50`` and read-looped to the cap without ever
    # writing. The seam is generic (``str``) so delegate adds
    # ``"delegate"`` without reworking the briefing.
    sub_turn_kind: str | None = None
    """``"fork"`` for fork children, ``"delegate"`` for delegate children
    (planned), ``None`` for the parent turn. Drives the sub-turn contract
    block in the budget briefing and the midpoint write-nudge below."""
    messages: list[dict[str, Any]] | None = None
    """The live message list of this turn, once assembled."""
    transcript_start: int = 0
    """Index in ``messages`` of this turn's own user message."""
    pending_approval_tool_call_id: str = ""
    pending_approval_recovery_item_id: str = ""
    model_requests: list[dict[str, Any]] = field(default_factory=list)
    """Verbatim snapshot of every model request issued this turn."""
    current_call_id: str = ""
    """The ``call_id`` of the model call in flight (Evidence Envelope §2).

    Minted when the iteration's request is built and cleared when the call
    finishes, so a telemetry publisher downstream of the call can name which
    call it is describing without threading the id through every signature.
    Empty means no call is in flight.
    """
    current_call_attempt: str = ""
    """Why the in-flight call happened (``primary`` and the extra-call kinds).

    Paired with ``current_call_id``: a reader joins on the id and reads the
    attempt to learn whether this was the iteration's first call or a fallback,
    truncation continuation, or retry inside it.
    """
    current_call_ref: str = ""
    """The ``r<sha256>`` ref of the request snapshot behind the in-flight call.

    Paired with ``current_call_id``: the token row carries it so a reader can
    address the exact request that produced the cost. Empty means the host
    registered no ``record_request`` hook, so there is no addressable ref —
    unknown, never a guess.
    """
    current_call_entry: dict[str, Any] | None = None
    """The ``turn_input.calls`` entry staged for the call in flight (Spec:
    MODEL-CALL-ARCHIVE §3). ``_record_request_snapshot`` attaches the very
    dict it appended to ``model_requests``; the paired response recorder
    stamps its ``response_ref`` in place after the call finishes. ``None``
    between calls or when no call is recordable.
    """
    action_tool_ids: set[str] = field(default_factory=set)
    """The side-effecting action tools the current mode declares (from
    ``mode_completion_effects``), resolved at turn start for parent and
    sub-turns alike and refreshed on every mid-turn mode handoff. Empty
    for modes with no write contract. Sub-turns: the briefing names these
    as the success criterion; the midpoint nudge fires when the child is
    past its iteration midpoint with zero of these called. Parent turns:
    the Phase-3 completion-contract check (Phase 8) blocks a clean exit
    whose receipt ledger has no entry for these tools (``no_tools`` —
    hallucinated success)."""
    write_nudge_fired: bool = False
    """One-shot guard for the midpoint write-nudge. Set True after the
    nudge is injected once so it does not repeat on every subsequent
    iteration. Reset to False only by a fresh ``_TurnState`` (one per
    turn / fork child), so each child gets exactly one nudge
    opportunity."""
    stalled_write_rescue_fired: bool = False
    """One-shot guard for the stalled-write rescue. Set True when a
    natural completion announced a write (``_STALLED_WRITE_PATTERNS``)
    while the receipt ledger shows zero write attempts — the rescue
    injects a one-shot dispatch directive into the next iteration's
    lifecycle briefing and must not repeat: a model that genuinely
    declines to write gets nudged once, then the turn is accepted
    honestly. Reset to False only by a fresh ``_TurnState``."""
    narrated_tool_call_rescue_fired: bool = False
    """One-shot guard for the narrated-tool-call salvage (the 2026-12-06
    turns 1435-1438 regression: glm-5.3:cloud / kimi-k3.1-pro:cloud wrote
    complete tool calls into ``reasoning_content`` in the provider's
    angle-tag markup and emitted nothing on the tool_calls channel —
    ``finish_reason='stop'``, empty ``content``, empty ``tool_calls``,
    cheap completions the burnout share-guard cannot see). The salvage
    continues one iteration with a re-issue directive so the model
    re-emits the call on the tool_calls channel; a second narrated-only
    completion ends the turn honestly. Reset to False only by a fresh
    ``_TurnState`` (one rescue per turn)."""
    read_loop_nudge_fired: bool = False
    """One-shot guard for the read-loop nudge — the reciprocal of
    ``write_nudge_fired`` for read-heavy turns. The 2026-08-27
    read-receipt fix exempted turns with read receipts from the
    midpoint write-nudge (correct: read-only work is honest), which
    left NO guard for a pure-read loop that never converges (the
    2026-09-04 executor fetch_page burn and the 2026-09-17 researcher
    web_search burn: 15 same-tool iterations, zero synthesis, paused at
    the stage cap). This nudge fires once at the stage threshold for
    turns with read/execute receipts and zero write attempts, telling
    the model to synthesize what it has and land it or yield."""
    retrieval_calls: int = 0
    """Count of retrieval-tool calls (thread read/search/find) dispatched
    this turn. Paired with ``retrieval_distinct_args`` to give the read-loop
    nudge its factual basis: repeats of the same call are the cheap signal
    that the model is paging in circles instead of gathering."""
    retrieval_distinct_args: set[str] = field(default_factory=set)
    """Distinct serialization of retrieval-tool call arguments this turn.
    A call whose arguments repeat an earlier one re-delivers content the
    model already holds; the nudge reports the repeat count."""
    dereference_calls: int = 0
    """Count of read-tool dereference calls (``ref=...`` expansions) this turn.

    Used by the dereference-budget guard to cap repeated expansion churn once
    the turn already has enough retrieved evidence to synthesize."""
    dereference_distinct_refs: set[str] = field(default_factory=set)
    """Distinct dereference refs expanded this turn.

    Paired with ``dereference_calls`` so the guard can distinguish broad
    retrieval (many distinct refs) from repeated expansion of refs already
    pulled into context."""
    consecutive_tool_errors: int = 0
    """Count of trailing dispatches to the same tool that returned an
    error (``ToolResult.error`` non-empty, ``OperationResult`` not
    success, or ``MCPToolResult.is_error``). Reset to 0 when a different
    tool is dispatched or the same tool succeeds. Used by the stage
    nudge to tell the model to synthesize what it has and diagnose the
    failure rather than retrying blindly."""
    last_error_tool: str = ""
    """The tool name that most recently returned an error. Paired with
    ``consecutive_tool_errors`` so the stage nudge can name the failing
    tool. Cleared when any tool succeeds."""
    routing_misfire_prose: bool = False
    """Set True by the synthesized-call required-params guard when the
    abort happened on a turn that dispatched ZERO real tools (the
    2026-09-02 executor misroute: a conversational question routed into a
    write-contract mode, the model answered in prose, the write-contract
    backstop synthesized its first action tool with ``{}``, and the guard
    aborted). The post-loop ``_parent_no_tools`` check reads this to
    surface the model's prose with the no-write warning footnote instead
    of replacing it with the hard ``no_tools`` block — the prose may be a
    genuine answer to the user's question, and the guard's own contract
    is "surfacing model prose". A turn that dispatched real tools never
    sets this (failed writes still block strictly)."""

    # ── Mode surface (F4: one state object, passed by reference) ──────
    # The turn loop's mode-scoped values. Before F4 these lived as ~13
    # loop locals packed into and unpacked out of a per-dispatch
    # ``_ToolDispatchLoopState`` round-trip — an out-parameter disguised
    # as a dataclass, with the same fact maintained in three places
    # (loop local, loop-state field, and here for content/handoff_to/
    # transitioned_to). They now live here, written in place by the loop
    # and its helpers. Live objects (ctx, mode_config, tool_schemas,
    # capability_manifest) are excluded from ``capture_state`` — the
    # continuation carries them in its own fields (context_json,
    # mode_config_json, routing_hint, chain_guidance, pre_handoff_text).
    mode_config: Any = None
    """The active mode's config. Rebound on every successful mid-turn
    handoff by the transition intercept."""
    ctx: Any = None
    """The turn's routing context object. Rebound on every successful
    mid-turn handoff."""
    tool_schemas: list[dict[str, Any]] = field(default_factory=list)
    """The active mode's tool schemas. Rebuilt on every successful
    mid-turn handoff."""
    capability_manifest: Any = None
    """The active mode's capability manifest. Rebound on every successful
    mid-turn handoff."""
    routing_hint: str = ""
    """The most recently computed routing hint for the active mode.
    Recomputed on handoffs and consumed by the briefing."""
    chain_advance_guidance: str = ""
    """One-shot chain-advance directive riding the next iteration's
    lifecycle briefing after a handoff leaves a residual intent gap."""
    pre_handoff_text: str = ""
    """Model text captured just before a mid-turn handoff, surfaced in the
    final result so the pre-handoff answer is not lost."""
    pending_yield: YieldAction | None = None
    """A forced yield armed by the lifecycle resolver (stuck-in-stage
    cap, iteration cap, recovery stall). Applied after the model's next
    completion: the loop breaks with the yield's question as content.
    Deliberately reset to ``None`` on suspension — the pause consumed it."""
    yielded: bool = False
    """True once the turn broke via a forced or model-emitted yield. The
    thread entry records it for durable resume. Deliberately reset to
    ``False`` on suspension."""

    # ── Intra-turn compaction (turn-1116) ────────────────────────────
    # The mid-turn context governor's per-turn state. ``cfg`` mirrors
    # kernel settings once per turn so the governor's decisions are
    # consistent even if the process-wide settings object is reloaded
    # mid-turn; ``estimator`` anchors on the kernel's counted request
    # tokens and advances with byte deltas; ``epoch_estimate`` implements
    # the growth hysteresis between batched ref-out epochs;
    # ``truncation_tripped`` is the one-way
    # output circuit-breaker (first finish_reason=length mid-turn).
    intra_turn_compaction: IntraTurnCompactionState = field(
        default_factory=IntraTurnCompactionState.from_settings
    )
    intra_turn_compaction_estimator: LiveArrayEstimator = field(default_factory=LiveArrayEstimator)
    history_ledger: HistoryLedger = field(default_factory=HistoryLedger)
    """Pack-declared history claims for this turn's tool results
    (``kernel.history``): drives the supersession epoch and the
    ``TurnResult.history`` block rehydration folds from."""
    truncation_tripped: bool = False
    """One-way output circuit-breaker: set at the FIRST mid-turn
    finish_reason=length. Further large emissions are kernel-blocked
    for the rest of the turn — a context-starved model cannot keep a
    behavioral rule (turn 1116 made ~90 hallucinated calls after its
    first truncation)."""

    # ── Within-turn read cache (Level C) ─────────────────────────────
    # Per-turn cache of read-tool call signatures → one-line abbreviations.
    # On a cache hit (the model re-requests the same path/line-range), the
    # dispatch path returns the abbreviation instead of re-running the tool
    # and appending a second full result to ``messages``. This is the
    # within-turn analog of cross-turn conversation compaction: it prevents
    # the linear prompt-token accumulation that burned 1.4M tokens on the
    # 2026-08-03 code review. The cache is keyed by a stable signature
    # derived from the tool id + sorted params (built by the caller); only
    # tools with ``effect == "read"`` and an authored
    # ``abbreviation_template`` are cached, so the kernel never names tool
    # ids. One cache per turn (no cross-turn leakage); reset by the fresh
    # ``_TurnState`` every turn and every fork child.
    read_cache: dict[str, str] = field(default_factory=dict)
    """Per-turn cache of read-tool signatures → abbreviations. Prevents
    re-reads from re-accumulating full tool output in the message
    history."""
    dispatch_scope_token: str = ""
    """Opaque per-turn (and per-child) token for host-side dispatch state.

    The kernel generates one value per turn — a fresh token for each fork or
    delegate child, distinct from the parent's — and hands it to
    ``ToolHooks.post_dispatch_result``. A host keys per-turn bookkeeping
    (for example "already injected this guidance") on it instead of guessing
    from message contents. Empty when no decoration hook is wired.

    The kernel assigns it and never interprets it: it carries no meaning
    beyond identity.
    """
    lifecycle_briefed: bool = False
    last_lifecycle_guidance: tuple[str, ...] = ()
    auto_approved_actions: int = 0
    auto_approval_limit: int = 0
    suspension_reason: str = ""
    token_cap_hit: bool = False
    provider_messages: list[dict[str, Any]] = field(default_factory=list)
    projected_message_count: int = 0
    request_context_budget: RequestContextBudget | None = None
    request_token_scales: dict[str, float] = field(default_factory=dict)


# ── Closure-free helper functions ──────────────────────────────────────────


async def emit_stage(
    state: _TurnState,
    on_stage_hook: Any,
    log: logging.Logger,
    label: str,
    data: dict[str, Any] | None = None,
) -> None:
    """Wrap ``hooks.lifecycle.on_stage`` with None-check and try/except.

    Failures are logged and swallowed — a transport error never breaks the
    turn.
    """
    if on_stage_hook is None:
        return
    payload = dict(data or {})
    payload.setdefault("iteration", state.iteration)
    payload.setdefault("_state.iteration", state.iteration)
    # Stamp the budget caps so the transport can render graphical
    # counters (pip rows / sparklines) against the correct denominator.
    # Always present; 0 means unlimited (the transport falls back to a
    # saturating counter in that case).
    payload.setdefault("max_iterations", state.max_iterations)
    payload.setdefault("max_tool_calls", state.max_tool_calls)
    payload.setdefault("max_handoffs", state.max_handoffs)
    try:
        await on_stage_hook(label, payload)
    except Exception as stage_exc:  # pylint: disable=broad-except
        log.debug("on_stage(%s) hook failed: %s", label, stage_exc, exc_info=True)


async def emit_tool_output(
    state: _TurnState,
    on_stage_hook: Any,
    log: logging.Logger,
    data: dict[str, Any],
) -> None:
    """Forward one incremental tool-output line to the transport.

    Streamed by tools that declare ``stream_output: true`` in their
    ``.tool.yml`` (the pack publishes on the ``lisa.tool_output`` event-bus
    topic; the host subscribes and re-emits here). Same failure-swallowing
    contract as :func:`emit_stage` — a slow or broken transport must never
    break the tool call — but deliberately NOT stamped with the iteration/
    cap bookkeeping: an output line is not a stage transition and must not
    touch the transport's counters.
    """
    if on_stage_hook is None:
        return
    try:
        await on_stage_hook("tool_output", dict(data))
    except Exception as stage_exc:  # pylint: disable=broad-except
        log.debug("on_stage(tool_output) hook failed: %s", stage_exc, exc_info=True)


def mcp_tool_caller(
    pool: MCPToolPool,
) -> Callable[[str, Mapping[str, Any]], Awaitable[ToolResult]]:
    """Bind ``ToolExecutionContext.mcp_tool_call`` to the turn's MCP pool."""

    async def call(tool_id: str, arguments: Mapping[str, Any]) -> ToolResult:
        result = await pool.call_tool(tool_id, dict(arguments))
        if result.is_error:
            return ToolResult(tool_id=tool_id, error=result.output_text or "tool error")
        return ToolResult(tool_id=tool_id, output_text=result.output_text or "")

    return call


async def mcp_tool_executor(
    tool_id: str,
    _ctx: Any,
    pool: MCPToolPool,
) -> ToolResult:
    """Bridge ``OperationExecutionContext.host.execute_tool`` to in-process tools.

    Catalog-driven: if the tool_id is in the internal tool catalog (discovered
    from packs), dispatch in-process via ``tools.registry.execute_tool``.
    Otherwise fall through to the MCP pool.  Declarative operations that need
    to call tools route through here.
    """
    from kernel.tools.registry import get_tool_catalog as _get_tools
    from kernel.turn_phases._post_turn import _to_tool_context

    tool_catalog = _get_tools()
    definition = tool_catalog.get(tool_id)
    if definition is not None and definition.implementation_module is not None:
        tool_ctx = _to_tool_context(tool_id, _ctx)
        tool_ctx.mcp_tool_call = mcp_tool_caller(pool)
        return await execute_tool(tool_id, tool_ctx)

    params = getattr(_ctx, "parameters", {}) or {}
    mcp_result = await pool.call_tool(tool_id, params)
    return ToolResult(
        tool_id=tool_id,
        output_text=mcp_result.output_text,
        error=mcp_result.output_text if mcp_result.is_error else "",
    )


def record_model_usage(
    state: _TurnState,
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
    mode_id: str = "",
) -> None:
    """Merge one completion's counters into the per-model accumulator.

    When ``mode_id`` is non-empty, also accumulate the same counters into
    ``per_mode_usage`` so the host's token accounting can attribute each
    model call to the mode that actually ran it — not just the turn's
    entry mode. This mirrors ``per_model_usage``; without it, a kernel-
    driven recursive handoff (plan → search → coding) merges every inner
    turn's tokens into the outer result and the host attributes them to
    the entry mode.

    Cache-efficiency v2: callers forward the durable event's nullable
    counters, so a ``None`` value (provider never surfaced the metric)
    contributes ``0`` to these operational accumulators — the same
    coercion ``merge_child_usage`` applies — while the durable event keeps
    ``None`` so unknown never masquerades as a measured zero.
    """
    p_tokens = _int(p)
    c_tokens = _int(c)
    t_tokens = _int(t)
    ct_tokens = _int(ct)
    rt_tokens = _int(rt)
    cc_tokens = _int(cc)
    d_ms = _float(d)
    lat_ms = _int(lat)

    mid = (getattr(model_def, "model_id", "") or "-").strip()
    entry = state.per_model_usage.setdefault(mid, {"model_id": mid})
    entry["prompt_tokens"] = entry.get("prompt_tokens", 0) + p_tokens
    entry["completion_tokens"] = entry.get("completion_tokens", 0) + c_tokens
    entry["total_tokens"] = entry.get("total_tokens", 0) + t_tokens
    entry["cached_tokens"] = entry.get("cached_tokens", 0) + ct_tokens
    entry["reasoning_tokens"] = entry.get("reasoning_tokens", 0) + rt_tokens
    entry["cache_creation_tokens"] = entry.get("cache_creation_tokens", 0) + cc_tokens
    entry["duration_ms"] = entry.get("duration_ms", 0.0) + d_ms
    entry["latency_ms"] = entry.get("latency_ms", 0) + lat_ms

    mid_mode = (mode_id or "").strip()
    if mid_mode:
        mode_entry = state.per_mode_usage.setdefault(mid_mode, {"mode_id": mid_mode})
        mode_entry["prompt_tokens"] = mode_entry.get("prompt_tokens", 0) + p_tokens
        mode_entry["completion_tokens"] = mode_entry.get("completion_tokens", 0) + c_tokens
        mode_entry["total_tokens"] = mode_entry.get("total_tokens", 0) + t_tokens
        mode_entry["cached_tokens"] = mode_entry.get("cached_tokens", 0) + ct_tokens
        mode_entry["reasoning_tokens"] = mode_entry.get("reasoning_tokens", 0) + rt_tokens
        mode_entry["cache_creation_tokens"] = mode_entry.get("cache_creation_tokens", 0) + cc_tokens
        mode_entry["duration_ms"] = mode_entry.get("duration_ms", 0.0) + d_ms
        mode_entry["latency_ms"] = mode_entry.get("latency_ms", 0) + lat_ms


def merge_child_usage(
    state: _TurnState,
    *,
    per_model_usage: list[dict[str, Any]] | None,
    per_mode_usage: list[dict[str, Any]] | None,
) -> None:
    """Merge a fork/delegate child's per-model/per-mode usage into the parent.

    Fork and delegate operations return ``ForkResult`` / ``DelegationResult``
    carrying the child turn's ``per_model_usage`` / ``per_mode_usage`` (every
    model / mode the child actually called). The parent turn loop calls this
    after the operation returns so ``/tokens`` attributes the child's tokens
    to the child's models/modes — not just the parent's resolved default.

    Without this, a multi-model fork or delegate shows only the parent's
    model in the per-model breakdown (the 2026-08-06 regression). Empty /
    ``None`` lists are no-ops (timeout / error / cancelled children, or
    operations that do not carry usage).
    """
    for entry in per_model_usage or []:
        mid = str(entry.get("model_id", "") or "-").strip() or "-"
        target = state.per_model_usage.setdefault(mid, {"model_id": mid})
        target["prompt_tokens"] = target.get("prompt_tokens", 0) + _int(
            entry.get("prompt_tokens", 0)
        )
        target["completion_tokens"] = target.get("completion_tokens", 0) + _int(
            entry.get("completion_tokens", 0)
        )
        target["total_tokens"] = target.get("total_tokens", 0) + _int(entry.get("total_tokens", 0))
        target["cached_tokens"] = target.get("cached_tokens", 0) + _int(
            entry.get("cached_tokens", 0)
        )
        target["reasoning_tokens"] = target.get("reasoning_tokens", 0) + _int(
            entry.get("reasoning_tokens", 0)
        )
        target["cache_creation_tokens"] = target.get("cache_creation_tokens", 0) + _int(
            entry.get("cache_creation_tokens", 0)
        )
        target["duration_ms"] = target.get("duration_ms", 0.0) + _float(
            entry.get("duration_ms", 0.0)
        )
        target["latency_ms"] = target.get("latency_ms", 0) + _int(entry.get("latency_ms", 0))
    for entry in per_mode_usage or []:
        mid = str(entry.get("mode_id", "") or "-").strip() or "-"
        target = state.per_mode_usage.setdefault(mid, {"mode_id": mid})
        target["prompt_tokens"] = target.get("prompt_tokens", 0) + _int(
            entry.get("prompt_tokens", 0)
        )
        target["completion_tokens"] = target.get("completion_tokens", 0) + _int(
            entry.get("completion_tokens", 0)
        )
        target["total_tokens"] = target.get("total_tokens", 0) + _int(entry.get("total_tokens", 0))
        target["cached_tokens"] = target.get("cached_tokens", 0) + _int(
            entry.get("cached_tokens", 0)
        )
        target["reasoning_tokens"] = target.get("reasoning_tokens", 0) + _int(
            entry.get("reasoning_tokens", 0)
        )
        target["cache_creation_tokens"] = target.get("cache_creation_tokens", 0) + _int(
            entry.get("cache_creation_tokens", 0)
        )
        target["duration_ms"] = target.get("duration_ms", 0.0) + _float(
            entry.get("duration_ms", 0.0)
        )
        target["latency_ms"] = target.get("latency_ms", 0) + _int(entry.get("latency_ms", 0))


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def processed_tokens(state: _TurnState) -> int:
    """Return tokens newly processed by providers this turn.

    Delegates to the shared cycle-free accounting helper so the compaction
    governor's effective-window cap and this budget rail can never drift.
    """
    return _token_accounting.processed_tokens(state.total_tokens, state.total_cached_tokens)


def budget_forces_final(
    state: _TurnState,
    turn_budget: TurnBudget | None,
    turn_start_mono: float,
) -> bool:
    """Return True when the turn budget is exhausted.

    A budget field set to 0 means unlimited and never forces.  When any
    nonzero field is exhausted, the model gets one more call — but with no
    tools advertised so it must produce a final text response.
    """
    if turn_budget is None:
        return False
    if turn_budget.max_tool_calls and state.total_tool_calls >= turn_budget.max_tool_calls:
        return True
    # Completion-based token rail: measures actual model work (output tokens),
    # not context re-send. ``max_total_tokens`` is the whole-turn envelope
    # over processed tokens (uncached input plus output).
    if turn_budget.max_completion_tokens and state.total_completion_tokens >= (
        turn_budget.max_completion_tokens
    ):
        return True
    if turn_budget.max_total_tokens and processed_tokens(state) >= turn_budget.max_total_tokens:
        return True
    if turn_budget.max_wall_ms:
        elapsed_ms = int((time.monotonic() - turn_start_mono) * 1000)
        if elapsed_ms >= turn_budget.max_wall_ms:
            return True
    return False


def _budget_remaining(
    state: _TurnState,
    turn_budget: TurnBudget | None,
) -> int | None:
    """Return remaining tool-call budget, or None when there is no cap."""
    if turn_budget is None or not turn_budget.max_tool_calls:
        return None
    return max(0, turn_budget.max_tool_calls - state.total_tool_calls)


#: Sentinel meaning "the router decision produced no model; fall through to the
#: next tier". Distinct from ``None`` because ``model_def`` itself may be None
#: yet still a terminal answer (finish / transition_to) that must be returned.
_NO_ROUTER_MODEL = object()


def _resolve_router_decision(
    decision: Any,
    state: _TurnState,
    resolve_model: Any,
    model_def: Any,
    log: logging.Logger,
) -> Any:
    """Resolve one router decision to a model definition.

    Terminal actions (``finish`` / ``transition_to``) are stored on
    ``state.pending_router_decision`` and the static ``model_def`` is
    returned — the turn loop inspects the pending decision afterwards and
    forces a final completion or a workflow transition. A ``model_id``
    action resolves the model directly; bare model-id strings (routers that
    skip the decision protocol) are tolerated the same way. Returns
    ``_NO_ROUTER_MODEL`` when the decision yields no model (the caller
    falls through to the legacy policy tier).
    """
    from kernel.seams.protocols import RouterDecision

    if isinstance(decision, RouterDecision):
        if decision.finish.strip() or decision.transition_to.strip():
            state.pending_router_decision = decision
            return model_def
        if decision.model_id.strip():
            resolved = resolve_model(decision.model_id.strip())
            if resolved is not None:
                state.effective_model = resolved
                return resolved
            log.warning(
                "model_router returned unknown model_id %r; falling back",
                decision.model_id,
            )
        return _NO_ROUTER_MODEL
    if isinstance(decision, str) and decision.strip():
        resolved = resolve_model(decision.strip())
        if resolved is not None:
            state.effective_model = resolved
            return resolved
    return _NO_ROUTER_MODEL


def resolve_iteration_model(
    state: _TurnState,
    iteration_num: int,
    hooks: Any,
    preferred_model_id: str,
    resolve_model: Any,
    *,
    model_def: Any,
    query: str,
    mode_id: str,
    turn_budget: TurnBudget | None,
    log: logging.Logger,
) -> Any:
    """Three-tier per-iteration model selection.

    1. ``ContextSeams.model_router`` — the formal ``ModelRouter`` Protocol
       with a widened ``RouterRequest`` (now including ``effective_model``).
    2. ``ModelPolicy.choose`` — the legacy duck-typed optional method.
    3. Static ``model_def`` — the once-resolved ``preferred_model_id``.

    ``route.mode_id`` and ``route.required_capabilities`` read the
    turn's routing context (``state.active_mode_id`` /
    ``state.required_capabilities``), which the single writer updates on
    every mid-turn handoff — a rule keying on the active mode matches
    post-handoff iterations too (the 2026-10-08 staleness fix).

    When the router returns a terminal action (``finish`` or
    ``transition_to``), the decision is stored on
    ``state.pending_router_decision`` and the static ``model_def`` is
    returned — the turn loop inspects the pending decision after this call
    and forces a final completion or a workflow transition accordingly.
    """
    from kernel.seams.protocols import (
        RouterDecision,
        RouterRequest,
    )

    state.pending_router_decision = None

    router = hooks.context_seams.model_router
    if router is not None:
        effective_ref = _effective_model_ref(state, model_def, preferred_model_id)
        req = RouterRequest(
            default_model_id=preferred_model_id,
            iteration=iteration_num,
            tool_calls_so_far=state.total_tool_calls,
            budget_remaining=_budget_remaining(state, turn_budget),
            query=query,
            last_tool_result=state.last_tool_result_text,
            has_tool_result=state.tool_results_received > 0,
            required_capabilities=state.required_capabilities,
            mode_id=state.active_mode_id or mode_id,
            effective_model=effective_ref,
        )
        try:
            decision = router.choose(req)
        except Exception:  # pylint: disable=broad-except
            log.warning(
                "model_router.choose failed (iteration=%d)",
                iteration_num,
                exc_info=True,
            )
            decision = None
        if isinstance(decision, RouterDecision):
            resolved = _resolve_router_decision(decision, state, resolve_model, model_def, log)
            if resolved is not _NO_ROUTER_MODEL:
                return resolved
    # Legacy duck-typed ``choose`` on ModelPolicy.
    policy = hooks.context_seams.model_policy
    choose_fn = getattr(policy, "choose", None)
    if callable(choose_fn):
        chosen_id = policy.choose(
            default_model_id=preferred_model_id,
            iteration=iteration_num,
            tool_calls_so_far=state.total_tool_calls,
            budget_remaining=_budget_remaining(state, turn_budget),
        )
        if isinstance(chosen_id, str) and chosen_id.strip():
            resolved = resolve_model(chosen_id.strip())
            if resolved is not None:
                state.effective_model = resolved
                return resolved
    state.effective_model = model_def
    return model_def


def _effective_model_ref(
    state: _TurnState,
    model_def: Any,
    preferred_model_id: str,
) -> RouterModelRef:
    """Build a RouterModelRef from the effective/preceding model.

    On iteration 1, ``state.effective_model`` is None (nothing has run yet),
    so we use ``model_def`` — the statically-resolved preferred model. On
    later iterations, ``state.effective_model`` carries the model actually
    selected in the preceding iteration.
    """
    source = state.effective_model if state.effective_model is not None else model_def
    if source is None:
        return RouterModelRef(model_id=preferred_model_id)
    return RouterModelRef(
        model_id=getattr(source, "model_id", "") or preferred_model_id,
        provider=getattr(source, "provider", "") or "",
        cost_tier=getattr(source, "cost_tier", "") or "",
        latency_tier=getattr(source, "latency_tier", "") or "",
        capabilities=tuple(getattr(source, "capabilities", ()) or ()),
        reasoning_model=bool(getattr(source, "reasoning_model", False)),
        thinking_model=bool(getattr(source, "thinking_model", False)),
        structured_reliability=_coerce_float(getattr(source, "structured_reliability", 0.0)),
        needs_guidance=bool(getattr(source, "needs_guidance", False)),
    )


def _coerce_float(value: Any) -> float:
    """Coerce a possibly-missing reliability value to a bounded float."""
    try:
        number = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if number < 0.0:
        return 0.0
    if number > 1.0:
        return 1.0
    return number
