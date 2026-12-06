# Evidence Envelope Specification

> **Status:** Partially implemented — see the implementation-status matrix
> below. Trace export remains proposed.
> **Order:** 1 of 4 in the observability and replay program.
> **Depends on:** nothing.
> **Unblocks:** [model call archive](./MODEL-CALL-ARCHIVE.md),
> [turn replay](./TURN-REPLAY.md), and
> [trace export and timeline](./TRACE-EXPORT-AND-TIMELINE.md).

## Goal

Make every durable evidence row self-describing, versioned, and addressable to
the exact model call, dispatch, run configuration, and parent turn that
produced it.

## Implementation status

| Capability | Status | Evidence |
| --- | --- | --- |
| Typed topic payloads with write-time allowlists | Implemented | `kernel/evidence.py` (`ENVELOPE_FIELDS`, per-topic payload models, `schema_version` per topic); the decision handler drops unknown keys at write; committed JSON Schemas under `schemas/` |
| `turn_id` per execution, stable across pause/resume | Implemented | `kernel/call_identity.py` (`mint_turn_id`); thread entries and ledger rows carry it |
| Call-level join keys (`call_id`, `attempt`) | Implemented | Thread `turn_input.calls[]`, token rows (`token_usage.py`), `turn.decision`, `tool.telemetry`, off-turn `model.request`; `stream_tool_fallback` and `truncation_continuation` attempts are recorded in the turn runner |
| `dispatch_id` including rejected dispatches | Implemented | `tool.telemetry`, `model.request` rows |
| Parent lineage (`parent_turn_id`, `parent_dispatch_id`) | Implemented | Fork/delegate child turns record both; top-level turns carry neither |
| Run manifest (`run_ref`, `mode_digest`) | Implemented | Content-addressed run manifest; thread entries and ledger rows carry `run_ref` |
| Reader joins (per-call cost, dispatch-to-tool-call, delegation tree) | Proposed | `sdk/forensics/reader.py` has no `call_id`/`parent_turn_id` join methods; the reader joins at turn granularity only |
| Pseudonymous thread-scoped token join | Implemented | `sdk/forensics/_logrec.py` (`filter_token_usage_owned`) matches the persisted `thread_pseudonym_id` via the read-only data-root key (`kernel.token_usage.read_pseudonym_secret`); the reader and the behavioural-signals scan both use it; a missing key leaves cost unknown, never zero |
| `trace_id` / `span_id` slots | Reserved only | Envelope fields exist; [trace export](./TRACE-EXPORT-AND-TIMELINE.md) is not implemented |
| Approval-ledger schema versioning | Open | Rows are treated as version 0 (see Open questions) |

## Non-goals

- No new ledger files. The existing ledgers (`decisions.jsonl`,
  `token-usage.jsonl`, `approvals.jsonl`) and the thread entry gain fields.
- No model response content. That is the
  [model call archive](./MODEL-CALL-ARCHIVE.md).
- No OpenTelemetry work. This spec reserves the `trace_id` and `span_id` slots;
  [trace export](./TRACE-EXPORT-AND-TIMELINE.md) fills them.

## Ledger posture

| Ledger | Versioned | Write-side allowlist | Join keys |
| --- | --- | --- | --- |
| `token-usage.jsonl` | `schema_version` (v3) | `_LEDGER_FIELDS` in [token_usage.py](../../kernel/src/kernel/token_usage.py) | turn, user, pseudonymous thread, `call_id` |
| `decisions.jsonl` | Per topic (`schema_version` on typed payloads) | Yes: [`DecisionTelemetryHandler`](../../kernel/src/kernel/decision_telemetry.py) drops unknown keys at write via `kernel.evidence` | turn, user, thread stem, `call_id`, `dispatch_id` |
| `approvals.jsonl` | Per the [approval ledger](../../runtime/src/runtime/approval_ledger.py) | Ledger-owned | turn, `request_id`, `tool_call_id`, `dispatch_id` |

The token ledger's posture — typed fields, an allowlist that drops unknown
keys at write, and "missing is unknown, never zero" — is the model this spec
extends to every topic; the decision handler now enforces the same
allowlist discipline.

## 1. Common envelope

Every row on every ledger carries the envelope below. Handler-stamped fields
are written by the ledger handler, never by publishers.

| Field | Stamped by | Meaning |
| --- | --- | --- |
| `topic` | handler | Existing topic name (`turn.decision`, `tool.telemetry`, …) |
| `schema_version` | publisher model | Integer version of this topic's payload schema |
| `emitted_at` | publisher | ISO 8601 UTC time the fact occurred |
| `logged_at` | handler | Existing append time |
| `sequence`, `ledger_instance` | handler | Existing loss-detection stamps, unchanged |
| `user_slug`, `thread_store_slug` | publisher | Existing scope keys, unchanged |
| `turn_index` | publisher | Existing join key; `null` still means "no turn" |
| `turn_id` | publisher | Stable per-execution identity (§4); distinct for child turns |
| `run_ref` | publisher | Content-addressed run manifest (§3) |
| `trace_id`, `span_id` | publisher | Reserved; `null` until trace export lands |

### Typed topic payloads

- Each topic has one typed payload model in the kernel and an allowlist
  derived from it, exactly like `_LEDGER_FIELDS`. The decision handler drops
  unknown keys at write instead of persisting arbitrary mappings.
- Payload schemas are exported as JSON Schema and committed under
  [`schemas/`](./schemas/) so non-Python hosts (the Go host) and readers can
  validate rows.
- The committed documents are a **write-time contract**. Their
  `additionalProperties: false` never becomes a historical validator: a field
  removed in a later version leaves older rows carrying the retired key.
  Readers tolerate unknown keys in historical rows. Each document restates
  this in a top-level `$comment`, and the schema directory's README carries
  the full rationale.
- Adding a field bumps the topic's `schema_version`. Removing or retyping a
  field is a hard cutover with a new version; readers never guess.

### Reader compatibility

- Readers accept every version up to the current one. A row with no
  `schema_version` is version 0 (legacy): read on a best-effort basis, never
  rejected, and counted in a read note, as pre-attribution rows already are.
- A row with a version newer than the reader understands is reported as
  unreadable, not silently skipped.

## 2. Call-level join keys

Attribution goes down to the individual model call and dispatch.

### Model call identity

Each model call gets a `call_id`, minted when the request is built, which is
unique within its turn. A call is identified by `(turn_id, iteration, attempt)`,
where `attempt` names why the call happened:

| `attempt` | When |
| --- | --- |
| `primary` | The iteration's first call |
| `stream_tool_fallback` | The streaming path fell back to `complete()` for the tool-call payload |
| `truncation_continuation` | A truncation rescue continued a cut-off completion |

The set is closed: an attempt value a reader does not know is a bug, not a new
case to guess at. The turn loop has no provider-error retry, so `retry` is not
a declared attempt.

The streaming fallback and truncation rescue make extra calls inside one
iteration; each is recorded with its own `call_id` and `attempt`
(`stream_tool_fallback`, `truncation_continuation`), so they are
distinguishable in `turn_input.calls`.

### Where the keys land

| Record | New fields |
| --- | --- |
| Thread entry `turn_input.calls[]` | `call_id`, `attempt` (alongside `iteration`, `ref`) |
| Token usage row | `call_id`, `iteration`, `request_ref` |
| `turn.decision` row | `call_id` of the call whose output the decision resolved; `stage_checkpoint_kind` / `stage_checkpoint_step` when the decision carried a soft pre-exhaustion checkpoint |
| `tool.telemetry` row | `dispatch_id`, `tool_call_id`, `call_id` of the requesting model call, `iteration` |
| `model.request` row (off-turn) | `call_id`, `dispatch_id` of the operation that made the call |
| Approval ledger row | `tool_call_id`, `dispatch_id` |

`dispatch_id` is minted per tool or operation dispatch, including rejected
dispatches, so a rejection row and its transcript tool result address each
other.

Checkpoint issuance is part of the decision payload, not a separate topic:
the kind and workflow-step id travel on the same row as the action that
carried them, so a forensic read can count checkpoints without a second
join. Rows written before schema version 3 simply omit the pair.

## 3. Run provenance

A turn's behavior is a function of code and content, not just inputs.
Replaying turn 900 under today's packs must be able to say what changed.

### Run manifest

The host builds one run manifest at startup and rebuilds it whenever packs,
modes, policy, or router configuration reload. It is stored once in the
result-object store and addressed as `run_ref` (`r<sha256>`).

The store is the existing result-object store, unchanged. It derives
`<base>.results/` from whatever base path it is given and content-addresses the
payload, so a host-wide store is simply a different base:
`<data-dir>/run` yields `<data-dir>/run.results/r<sha256>.json`. The manifest is
run configuration rather than thread data, so it is deliberately not written
through a thread base — that keeps it out of per-thread archives and per-thread
redaction scope. `HostPaths.run_dir()` still owns the separate per-session
`<data-dir>/run/<session_key>` tree.

Storing is idempotent: an unchanged effective configuration hashes to the same
bytes and therefore resolves to the same `run_ref`.

| Field | Content |
| --- | --- |
| `lisa` | Installed versions of `kernel`, `runtime`, `sdk`, and `mcp_server` |
| `packs[]` | Name, version, and a content hash of each installed pack's tree |
| `config` | Content hashes of the resolved mode, policy, and router configuration |
| `model_data_version` | Effective model data version (see [model data layers](./implemented/MODEL-DATA-LAYERS.md)) |
| `host` | Host type and host protocol version |
| `python` | Interpreter version |

The manifest never contains filesystem paths, environment variables, or
credentials. Pack identity is name, version, and hash, not install location.

### Per-turn stamps

- Thread entries gain `run_ref` and `mode_digest`: the content hash of the
  resolved mode definition the turn actually ran (after overrides).
- Every ledger row carries `run_ref` via the envelope.
- Neither field is ever back-filled: a manifest change stamps subsequent
  entries and rows and leaves history as it was written.

## 4. Lineage

### Turn identity

Every execution gets a `turn_id`, minted once at turn start by
`kernel.call_identity.mint_turn_id()` and carried on `TurnIdentity`. It is a
top-level thread-entry field and an envelope field, so it reaches ledger rows
through the same `common` context dict that carries `turn_index`.

`turn_id` is deliberately not a replacement for `turn_index`.

| Field | Means | Scope |
| --- | --- | --- |
| `turn_index` | Position of the turn within one thread | One thread |
| `turn_id` | This one execution | Host-wide |

A thread entry records both. A resumed continuation reuses the `turn_id` it
already owns rather than minting a second one, because a pause and resume is
one execution, not two.

### Child turns

Fork and delegate child turns ([`_child_turn.py`](../../kernel/src/kernel/turn_phases/_child_turn.py))
mint their own identity and record the parent's:

- mint their own `turn_id`;
- carry `parent_turn_id` — the parent turn's `turn_id`;
- carry `parent_dispatch_id` — the `dispatch_id` of the fork or delegate
  dispatch that spawned them (§2);
- keep the parent's `turn_index`, because they belong to the parent's thread
  turn.

The dispatch key is threaded from the operation that builds the spec:
`DelegationSpec.dispatch_id` and `ForkSpec.dispatch_id` are populated from
`ctx.dispatch_id`. Without that, the child spawn site has no way to name the
dispatch that created it, and `parent_dispatch_id` could only ever be empty.

Both parent keys are empty on a top-level turn and neither is ever back-filled,
so the lineage forms a tree rather than a graph of empty strings. This gives a
tree under each `turn_index` that both the forensic reader and trace export can
render.

## 5. Reader changes

[`ForensicReader`](../../sdk/src/sdk/forensics/reader.py) and
[`render_bundle`](../../sdk/src/sdk/forensics/render.py):

- join token rows to calls by `call_id` and render per-call cost under each
  iteration;
- join dispatch rows to transcript tool calls by `tool_call_id`;
- render the delegation tree from `parent_turn_id`;
- name the run manifest per turn, and flag when consecutive turns ran under
  different manifests;
- report legacy (version 0) and unreadable rows in read notes.

## 6. Privacy

- Envelope and payload fields are identifiers, counts, hashes, statuses, and
  bounded reasons. No prompt, response, or tool-argument content.
- Allowlists are enforced at write, so a publisher bug cannot leak content to
  disk.
- `run_ref` objects are host-wide and contain no user data.

## Acceptance

- A schema test asserts every publisher's payload validates against its
  committed JSON Schema, and that the decision handler drops unknown keys.
- A turn with a streaming tool-call fallback produces two `turn_input.calls`
  entries with distinct `call_id`s and `attempt` values, and two token rows
  that join to them.
- A failed dispatch row joins to exactly one transcript tool result by
  `tool_call_id`.
- A delegate child's rows carry its own `turn_id`, the parent's `turn_index`,
  and `parent_dispatch_id` equal to the delegate dispatch's `dispatch_id`.
  Fork children satisfy the same contract.
- A top-level turn's thread entry carries `turn_id` but neither parent key, so
  the lineage forms a tree rather than a chain of empty strings.
- A resumed continuation keeps its original `turn_id` instead of minting a
  second identity for one execution.
- Reloading a pack changes `run_ref`; the next thread entry records the new
  one.
- Legacy rows still render, with a read note counting them.

## Open questions

- How to version the approval ledger's existing rows without rewriting the
  file. The default is to treat them as version 0.
