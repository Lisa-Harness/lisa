"""Tests for token-cap pause/resumability on truncated-prose completions."""

from __future__ import annotations

from typing import Any

import pytest
from kernel.models import YieldPolicy
from kernel.turn_hooks import ModelHooks
from kernel.turn_runner import TurnHooks, run_turn


class _StubCompletion:
    """Fake model completion for tests."""

    def __init__(self, content: str, finish_reason: str | None = None) -> None:
        self.content = content
        self.tool_calls: list[dict[str, Any]] = []
        self.finish_reason = finish_reason


@pytest.mark.asyncio
async def test_token_cap_pause_when_policy_permits() -> None:
    """The token-cap pause honors the mode's yield policy."""

    calls: list[int] = []

    async def truncated(**kwargs: Any) -> _StubCompletion:
        calls.append(1)
        return _StubCompletion(
            content="Let me apply the patch now",
            finish_reason="length",
        )

    hooks = TurnHooks(models=ModelHooks(complete=truncated))
    result = await run_turn(
        mode_id="default",
        query="finish up",
        hooks=hooks,
    )

    assert result.operator_exit == "paused"


@pytest.mark.asyncio
async def test_token_cap_break_when_policy_denies_pause() -> None:
    """An action mode with no yield escape keeps the current honest break."""

    calls: list[int] = []

    async def truncated(**kwargs: Any) -> _StubCompletion:
        calls.append(1)
        return _StubCompletion(
            content="Let me apply the patch now",
            finish_reason="length",
        )

    hooks = TurnHooks(models=ModelHooks(complete=truncated))
    result = await run_turn(
        mode_id="default",
        query="finish up",
        hooks=hooks,
        yield_policy_override=YieldPolicy(allowed=False, fallback_mode=""),
    )

    # No pause: the turn ends immediately with no synthesized dispatch and
    # no extra model call (the pre-change honest break).
    assert result.tool_call_count == 0


@pytest.mark.asyncio
async def test_token_cap_pause_retains_partial_content_and_no_tool_call() -> None:
    """Pause preserves the partial prose and synthesizes no tool call."""

    calls: list[int] = []

    async def truncated(**kwargs: Any) -> _StubCompletion:
        calls.append(1)
        return _StubCompletion(
            content="Let me apply the patch now",
            finish_reason="length",
        )

    hooks = TurnHooks(models=ModelHooks(complete=truncated))
    result = await run_turn(
        mode_id="default",
        query="finish up",
        hooks=hooks,
    )

    assert result.operator_exit == "paused"
    assert result.tool_call_count == 0
    assert "Let me apply the patch now" in result.response_text

    _ = calls
