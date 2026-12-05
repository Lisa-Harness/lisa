"""Thread-store hash-chain verification (tamper evidence).

Tests the reader side against stores built to the on-disk spec: entry
``prev_entry_sha256`` links, sealed-segment ``tail_sha256`` index fields,
pre-chain legacy history, and the divergence reports for each tamper
shape. The writer side (runtime appends/stamps) is covered by
``runtime/tests/test_thread_chain_writes.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sdk.thread import ChainVerification, verify_chain


def _entry_line(turn: int, prev: str = "", **overrides: object) -> str:
    entry: dict = {
        "timestamp_utc": f"2026-10-30T1{turn}:00:00+00:00",
        "turn": turn,
        "user_slug": "u",
        "mode_id": "default",
        "query": f"q{turn}",
        "response_text": f"r{turn}",
    }
    if prev:
        entry["prev_entry_sha256"] = prev
    entry.update(overrides)
    return json.dumps(entry, ensure_ascii=False)


def _active_sha(line: str) -> str:
    import hashlib

    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def _write_active(base: Path, lines: list[str]) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    (Path(f"{base}.current.jsonl")).write_text(
        "\n".join(lines) + "\n" if lines else "", encoding="utf-8"
    )


def _seal(base: Path, seg_id: str, lines: list[str]) -> str:
    """Write a fake sealed segment + index line; return the tail hash."""
    import hashlib

    import zstandard

    raw = ("\n".join(lines) + "\n").encode("utf-8")
    Path(f"{base}.{seg_id}.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw))
    tail = hashlib.sha256(lines[-1].encode("utf-8")).hexdigest()
    record = {
        "seg_id": seg_id,
        "turn_lo": 0,
        "turn_hi": len(lines) - 1,
        "ts_lo": "",
        "ts_hi": "",
        "bytes_raw": len(raw),
        "bytes_zst": 0,
        "tail_sha256": tail,
    }
    index_path = Path(f"{base}.index.jsonl")
    with index_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return tail


# ── Clean stores ──────────────────────────────────────────────────────


def test_clean_active_chain(tmp_path: Path) -> None:
    base = tmp_path / "u"
    line0 = _entry_line(0)  # chain head: no link
    line1 = _entry_line(1, prev=_active_sha(line0))
    line2 = _entry_line(2, prev=_active_sha(line1))
    _write_active(base, [line0, line1, line2])

    result = verify_chain(base)
    assert result.ok
    assert result.chained_entries == 2
    assert result.unchained_entries == 1  # the head is honestly unchained
    assert result.head_sha256 == _active_sha(line2)
    assert result.first_divergence == ""


def test_clean_chain_across_seal_boundary(tmp_path: Path) -> None:
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    tail = _seal(base, "0001", [line0, line1])
    line2 = _entry_line(2, prev=tail)  # post-seal link comes from the index
    _write_active(base, [line2])

    result = verify_chain(base)
    assert result.ok
    assert result.chained_entries == 2
    assert result.verified_seals == 1
    assert result.unchained_seals == 0


def test_legacy_pre_chain_store_is_honestly_unchained(tmp_path: Path) -> None:
    base = tmp_path / "u"
    _write_active(base, [_entry_line(0), _entry_line(1), _entry_line(2)])

    result = verify_chain(base)
    assert result.ok  # predating the chain is not tampering
    assert result.chained_entries == 0
    assert result.unchained_entries == 3


def test_empty_store(tmp_path: Path) -> None:
    result = verify_chain(tmp_path / "u")
    assert result.ok
    assert result.head_sha256 == ""


# ── Tamper shapes ─────────────────────────────────────────────────────


def test_edited_active_entry_breaks_the_next_link(tmp_path: Path) -> None:
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    line2 = _entry_line(2, prev=_active_sha(line1))
    _write_active(base, [line0, line1, line2])

    tampered = _entry_line(1, prev=_active_sha(line0), response_text="rewritten")
    assert tampered != line1
    _write_active(base, [line0, tampered, line2])

    result = verify_chain(base)
    assert not result.ok
    assert "chain link does not match" in result.first_divergence


def test_deleted_active_entry_is_detected(tmp_path: Path) -> None:
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    line2 = _entry_line(2, prev=_active_sha(line1))
    _write_active(base, [line0, line1, line2])

    _write_active(base, [line0, line2])  # entry 1 removed

    result = verify_chain(base)
    assert not result.ok
    assert result.first_divergence


def test_edited_sealed_entry_is_detected(tmp_path: Path) -> None:
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    tail = _seal(base, "0001", [line0, line1])
    line2 = _entry_line(2, prev=tail)
    _write_active(base, [line2])

    # Rewrite entry 0 inside the sealed segment (recompress coherently).
    import zstandard

    tampered = _entry_line(0, query="falsified history")
    raw = ("\n".join([tampered, line1]) + "\n").encode("utf-8")
    Path(f"{base}.0001.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw))

    result = verify_chain(base)
    assert not result.ok
    assert "chain link does not match" in result.first_divergence


def test_edited_index_terminal_hash_is_detected(tmp_path: Path) -> None:
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    _seal(base, "0001", [line0, line1])
    _write_active(base, [])

    index_path = Path(f"{base}.index.jsonl")
    record = json.loads(index_path.read_text().splitlines()[0])
    record["tail_sha256"] = "f" * 64
    index_path.write_text(json.dumps(record) + "\n")

    result = verify_chain(base)
    assert not result.ok
    assert "index terminal hash" in result.first_divergence


def test_stripped_link_mid_chain_is_detected(tmp_path: Path) -> None:
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    line2 = _entry_line(2, prev=_active_sha(line1))
    _write_active(base, [line0, line1, line2])

    stripped = _entry_line(1)  # attacker removes the link field
    _write_active(base, [line0, stripped, line2])

    result = verify_chain(base)
    assert not result.ok
    # Detection lands on the successor's now-dangling link.
    assert "chain link does not match" in result.first_divergence


def test_verification_continues_after_first_divergence(tmp_path: Path) -> None:
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    line2 = _entry_line(2, prev=_active_sha(line1))
    # Two independent rewrites: entry 1's content changed (breaking the
    # link its successor recorded) and entry 0's content changed (breaking
    # the link entry 1 recorded) — one store, two divergences to report.
    tampered1 = _entry_line(1, prev=_active_sha(line0), response_text="rewritten")
    tampered0 = _entry_line(0, query="falsified")
    _write_active(base, [tampered0, tampered1, line2])

    result = verify_chain(base)
    assert not result.ok
    assert len(result.divergences) == 2
    assert result.first_divergence == result.divergences[0]


# ── Model shape ────────────────────────────────────────────────────────


def test_verification_result_is_frozen_dataclass(tmp_path: Path) -> None:
    from dataclasses import FrozenInstanceError

    result = verify_chain(tmp_path / "u")
    assert isinstance(result, ChainVerification)
    with pytest.raises(FrozenInstanceError):  # frozen: audit results are immutable
        result.ok = False  # type: ignore[misc]


def test_clean_store_notarizable_head(tmp_path: Path) -> None:
    """The head value an external notary would capture."""
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    _write_active(base, [line0, line1])
    result = verify_chain(base)
    assert result.head_sha256 == _active_sha(line1)


@pytest.mark.parametrize("content", [None, b"not zstd", b""])
def test_unreadable_seal_is_a_divergence(tmp_path: Path, content: bytes | None) -> None:
    base = tmp_path / "u"
    _seal(base, "0001", [_entry_line(0)])
    sealed = Path(f"{base}.0001.jsonl.zst")
    if content is None:
        sealed.unlink()
    else:
        sealed.write_bytes(content)
    result = verify_chain(base)
    assert not result.ok
    assert result.first_divergence == "sealed segment 0001: unreadable or empty"
    assert result.verified_seals == 0
    assert result.chained_entries == 0


@pytest.mark.parametrize("malformed", ["{", "[]", "null"])
def test_malformed_entry_is_not_skipped(tmp_path: Path, malformed: str) -> None:
    base = tmp_path / "u"
    successor = _entry_line(1, prev=_active_sha(malformed))
    _write_active(base, [malformed, successor])
    result = verify_chain(base)
    assert not result.ok
    assert "active segment line 1: malformed entry" in result.first_divergence
    assert len(result.divergences) == 1
    assert result.chained_entries == 1
    assert result.head_sha256 == _active_sha(successor)


def test_missing_link_after_chain_started_is_not_legacy(tmp_path: Path) -> None:
    base = tmp_path / "u"
    head = _entry_line(0)
    _write_active(base, [head, _entry_line(1, prev=_active_sha(head)), _entry_line(2)])
    result = verify_chain(base)
    assert not result.ok
    assert "chain link missing mid-history" in result.first_divergence
    assert result.unchained_entries == 1


def test_legacy_seal_without_hash_is_reported(tmp_path: Path) -> None:
    base = tmp_path / "u"
    _seal(base, "0001", [_entry_line(0)])
    index = Path(f"{base}.index.jsonl")
    record = json.loads(index.read_text(encoding="utf-8"))
    del record["tail_sha256"]
    index.write_text(json.dumps(record) + "\n", encoding="utf-8")
    result = verify_chain(base)
    assert result.ok
    assert result.unchained_seals == 1
    assert result.verified_seals == 0


def test_sealed_terminal_entry_tamper_is_detected_via_index_tail(tmp_path: Path) -> None:
    """A sealed segment's terminal entry is independently anchored.

    The index records the terminal raw line's hash, so mutating the last
    entry of a sealed segment is detected even without an in-segment
    successor: the index tail hash no longer matches the segment's raw
    terminal line.
    """
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    _seal(base, "0001", [line0, line1])
    _write_active(base, [])

    # Mutate the sealed segment's terminal entry (same raw-line length,
    # coherent recompression) while leaving the index record untouched.
    import zstandard

    tampered = _entry_line(1, prev=_active_sha(line0), response_text="rX")
    assert len(tampered) == len(line1)
    raw = ("\n".join([line0, tampered]) + "\n").encode("utf-8")
    Path(f"{base}.0001.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw))

    result = verify_chain(base)
    assert result.ok is False
    assert "index terminal hash" in result.first_divergence


def test_active_tail_payload_mutation_is_not_independently_anchored(tmp_path: Path) -> None:
    """The active segment's newest entry has no successor or index anchor.

    Mutating a non-link payload field in the newest active entry — same
    raw-line length, prev_entry_sha256 preserved, no index record for the
    active segment — changes head_sha256 but produces no divergence:
    nothing links forward to the newest entry yet. External notarization
    of head_sha256 is what closes this window.
    """
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    line2 = _entry_line(2, prev=_active_sha(line1))
    _write_active(base, [line0, line1, line2])

    before = verify_chain(base)
    assert before.ok
    assert before.chained_entries == 2

    tampered = _entry_line(2, prev=_active_sha(line1), response_text="rX")
    assert len(tampered) == len(line2)
    _write_active(base, [line0, line1, tampered])

    result = verify_chain(base)
    assert result.ok is True
    assert result.divergences == []
    assert result.first_divergence == ""
    assert result.chained_entries == before.chained_entries
    assert result.head_sha256 == _active_sha(tampered)


# ── Read-only triage ─────────────────────────────────────────────────────


def test_triage_classifies_each_tamper_shape(tmp_path: Path) -> None:
    """Every divergence lands in exactly one structural category.

    One store, three damage shapes: a malformed line, a rewritten entry
    (predecessor mismatch on its successor), and a stripped link
    mid-history. The triage rows must classify each without conversation
    content — only segment, line, turn, and the prose detail.
    """
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    line2 = _entry_line(2, prev=_active_sha(line1))
    malformed = "{"
    _write_active(base, [malformed, line1, line2])

    result = verify_chain(base)
    assert not result.ok
    categories = [row.category for row in result.triage]
    assert "malformed_entry" in categories
    assert "predecessor_mismatch" in categories
    assert result.triage_counts["malformed_entry"] == 1
    assert result.triage_counts["predecessor_mismatch"] == 1
    for row in result.triage:
        assert row.segment == "active segment"
        assert row.line >= 1
        # No conversation content in triage: only positions, turns, hashes.
        assert row.category in {
            "malformed_entry",
            "missing_link",
            "predecessor_mismatch",
            "unreadable_segment",
            "seal_hash_mismatch",
        }


def test_triage_locates_missing_link_by_segment_line_and_turn(tmp_path: Path) -> None:
    """A stripped mid-history link is classified and located precisely."""
    base = tmp_path / "u"
    head = _entry_line(0)
    stripped = _entry_line(1, prev=_active_sha(head))
    _write_active(base, [head, stripped, _entry_line(2)])

    result = verify_chain(base)
    assert not result.ok
    row = result.triage[0]
    assert row.category == "missing_link"
    assert row.segment == "active segment"
    assert row.line == 3
    assert row.turn == 2


def test_triage_counts_are_exact_beyond_the_row_cap(tmp_path: Path) -> None:
    """``triage_counts`` stays exact when ``triage`` rows hit the cap."""
    import sdk.thread._verify as verify_module

    base = tmp_path / "u"
    # 60 malformed lines: more divergences than TRIAGE_LIMIT (50).
    lines = ["{"] * 60
    _write_active(base, lines)

    result = verify_chain(base)
    assert not result.ok
    assert len(result.triage) == verify_module.TRIAGE_LIMIT
    assert result.triage_counts["malformed_entry"] == 60
    assert len(result.divergences) == 60


def test_triage_names_the_sealed_segment_for_seal_and_unreadable(tmp_path: Path) -> None:
    """Seal-side damage is attributed to its segment id."""
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    _seal(base, "0001", [line0, line1])
    _write_active(base, [])

    index_path = Path(f"{base}.index.jsonl")
    record = json.loads(index_path.read_text().splitlines()[0])
    record["tail_sha256"] = "f" * 64
    index_path.write_text(json.dumps(record) + "\n")

    result = verify_chain(base)
    assert not result.ok
    row = result.triage[0]
    assert row.category == "seal_hash_mismatch"
    assert row.segment == "sealed segment 0001"


def test_triage_is_empty_for_a_clean_store(tmp_path: Path) -> None:
    """A verified store carries no triage rows and empty counts."""
    base = tmp_path / "u"
    line0 = _entry_line(0)
    line1 = _entry_line(1, prev=_active_sha(line0))
    _write_active(base, [line0, line1])

    result = verify_chain(base)
    assert result.ok
    assert result.triage == []
    assert result.triage_counts == {}
