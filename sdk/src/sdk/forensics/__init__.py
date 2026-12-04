"""Forensic reading of Lisa's own turn evidence.

Answers "what actually happened, and why?" from durable records rather than
from prose: the thread store (what was said and routed), the decision ledger
(why the loop chose each action), the dispatch ledger (what ran, how long, and
what failed), and the cost log (what it spent) — joined on ``turn_index``.

Why this lives in the SDK
-------------------------
The host (``runtime.introspect``) and the introspect pack both need the same
parsing, but packs may not import ``runtime``. Keeping the reader here means
one implementation with two consumers, instead of the two independent log
parsers that previously drifted far enough apart for one to read a field the
other never wrote.

Public surface
--------------
- :class:`ForensicReader` — compose one bounded bundle
- :func:`render_bundle` — the single Markdown formatter
- :class:`ForensicBundle` and the evidence records it holds

Reading is strictly read-only and path-derived from an injected data root, so
a caller cannot address evidence outside it.
"""

from __future__ import annotations

from sdk.forensics._join import (
    build_bundle,
    cost_from_record,
    decision_from_record,
    dispatch_from_record,
    turn_from_entry,
)
from sdk.forensics._logrec import (
    DEFAULT_BACKUP_SEGMENTS,
    DEFAULT_MAX_BYTES,
    JsonlTail,
    OwnedRecords,
    check_schema_version,
    filter_owned,
    filter_token_usage_owned,
    filter_window,
    in_window,
    parse_ts,
    read_jsonl_tail,
    record_ts,
    rotated_segments,
)
from sdk.forensics._models import (
    BundleSources,
    CallCost,
    CostRecord,
    DecisionRecord,
    DelegationNode,
    DispatchRecord,
    ForensicBundle,
    RunManifestChange,
    TurnEvidence,
)
from sdk.forensics._schema import SCHEMA_VERSION_CURRENT
from sdk.forensics.reader import (
    DEFAULT_LOG_ERROR_LIMIT,
    DEFAULT_MAX_TURNS,
    DEFAULT_WINDOW_SECONDS,
    ForensicReader,
)
from sdk.forensics.render import DETAILED_TURN_LIMIT, render_bundle, render_turn_line
from sdk.forensics.signals import (
    DEFAULT_SCAN_BYTES,
    DEFAULT_SCAN_RECORDS,
    DEFAULT_WINDOW_TURNS,
    BehavioralSignals,
    SignalThresholds,
    compute_behavioral_signals,
    render_signals,
)

__all__ = [
    "DEFAULT_BACKUP_SEGMENTS",
    "DEFAULT_LOG_ERROR_LIMIT",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_TURNS",
    "DEFAULT_SCAN_BYTES",
    "DEFAULT_SCAN_RECORDS",
    "DEFAULT_WINDOW_SECONDS",
    "DEFAULT_WINDOW_TURNS",
    "DETAILED_TURN_LIMIT",
    "SCHEMA_VERSION_CURRENT",
    "BehavioralSignals",
    "BundleSources",
    "CallCost",
    "CostRecord",
    "DecisionRecord",
    "DelegationNode",
    "DispatchRecord",
    "ForensicBundle",
    "ForensicReader",
    "JsonlTail",
    "OwnedRecords",
    "RunManifestChange",
    "SignalThresholds",
    "TurnEvidence",
    "build_bundle",
    "check_schema_version",
    "compute_behavioral_signals",
    "cost_from_record",
    "decision_from_record",
    "dispatch_from_record",
    "filter_owned",
    "filter_token_usage_owned",
    "filter_window",
    "in_window",
    "parse_ts",
    "read_jsonl_tail",
    "record_ts",
    "render_bundle",
    "render_signals",
    "render_turn_line",
    "rotated_segments",
    "turn_from_entry",
]
