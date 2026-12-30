"""Unit tests for SessionService._check passing sent_memories/stuck and tracing early same_memories abstention."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.response_models import ReflectResult, TokenUsage, ToolCallTrace
from hindsight_api.engine.sessions import watch as W
from hindsight_api.engine.sessions.models import MomentRecord, ThoughtLog
from hindsight_api.engine.sessions.service import SessionService
from hindsight_api.models import RequestContext


class _FakeConn:
    def __init__(self, watch_state: W.WatchState) -> None:
        self.watch_state = watch_state
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
        return {"watch_state": self.watch_state.model_dump(mode="json"), "thought_count": 1}

    async def execute(self, sql: str, *args: Any) -> None:
        self.executed.append((sql, args))

    def parse_json(self, val: Any) -> Any:
        return val


class _FakeEngine:
    def __init__(self, conn: _FakeConn, reflect_result: ReflectResult) -> None:
        self._conn = conn
        self.reflect_calls: list[dict[str, Any]] = []
        self._reflect_result = reflect_result

    async def _get_backend(self) -> _FakeEngine:
        return self

    async def acquire(self) -> _FakeConn:
        return self._conn

    async def release(self, _conn: _FakeConn) -> None:
        pass

    async def reflect_async(self, **kwargs: Any) -> ReflectResult:
        self.reflect_calls.append(kwargs)
        return self._reflect_result


@pytest.mark.asyncio
async def test_session_check_passes_sent_memories_and_records_early_same_memories_abstain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SessionService._check passes state.sent_memories and stuck into reflect_async, and records
    an explicit repeat_reason='same_memories' + early_abstain trace step when reflect abstains early."""
    import hindsight_api.engine.sessions.service as svc_mod

    state = W.WatchState(goal="Fix rounding", sent=["Keep HALF_DOWN."], sent_memories=["m1", "m2"])
    conn = _FakeConn(state)
    prior_thought = ThoughtLog(
        seq=1,
        number=42,
        text="Keep HALF_DOWN.",
        trigger="request",
        moment="Fix rounding",
        memory_ids=["m1"],
        created_at=datetime.now(timezone.utc),
    )
    reflect_result = ReflectResult(
        text="",
        abstained=True,
        abstain_reason="same_memories",
        based_on={
            "world": [],
            "experience": [],
            "opinion": [],
            "observation": [],
            "mental-models": [],
            "directives": [],
        },
        usage=TokenUsage(input_tokens=10, output_tokens=2, total_tokens=12),
        tool_trace=[
            ToolCallTrace(
                tool="search_observations",
                input={"query": "rounding"},
                output={"observations": [{"id": "m1", "text": "Keep HALF_DOWN."}]},
                duration_ms=15,
                started_at_ms=100,
                iteration=1,
            )
        ],
        llm_trace=[],
    )
    engine = _FakeEngine(conn, reflect_result)
    service = SessionService(cast(MemoryEngine, engine))

    monkeypatch.setattr(svc_mod, "_thoughts_numbered", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc_mod, "_recent_thoughts", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc_mod, "_thoughts", AsyncMock(return_value=[prior_thought]))

    recorded: list[MomentRecord] = []

    async def _fake_record(
        _conn: Any,
        _bank_id: str,
        _session_id: str,
        records: list[MomentRecord],
        _note: Any,
    ) -> None:
        recorded.extend(records)

    monkeypatch.setattr(service, "_record", _fake_record)

    work_moment = W.Moment(trigger="work", text='agent called Edit: {"file_path": "pay/rounding.py"}', recent=[])
    await service._check("bank-1", "sess-1", work_moment, state, RequestContext())

    assert len(engine.reflect_calls) == 1
    assert engine.reflect_calls[0]["_prior_memory_ids"] == ["m1", "m2"]
    assert engine.reflect_calls[0]["_stuck"] is False

    assert len(recorded) == 1
    rec = recorded[0]
    assert rec.outcome == "repeat"
    assert rec.repeat_reason == "same_memories"
    assert rec.repeat_of == 42
    assert rec.thought is None
    assert rec.trace is not None
    assert any(s.kind == "early_abstain" and s.detail == "same_memories" for s in rec.trace.steps)
    assert [m.id for m in rec.trace.memories] == ["m1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trigger", "text", "expected_stuck"),
    [
        ("request", "Fix half-cent rounding in pay/rounding.py", True),
        ("work", "Bash failed: pytest exited with code 1", True),
        ("work", 'agent called Edit: {"file_path": "pay/rounding.py"}', False),
    ],
)
async def test_session_check_computes_stuck_before_reflect_async(
    monkeypatch: pytest.MonkeyPatch,
    trigger: W.Trigger,
    text: str,
    expected_stuck: bool,
) -> None:
    import hindsight_api.engine.sessions.service as svc_mod

    state = W.WatchState(goal="Fix rounding", sent_memories=["m1"])
    conn = _FakeConn(state)
    reflect_result = ReflectResult(
        text="",
        abstained=True,
        abstain_reason=None,
        based_on={
            "world": [],
            "experience": [],
            "opinion": [],
            "observation": [],
            "mental-models": [],
            "directives": [],
        },
        usage=TokenUsage(),
        tool_trace=[],
        llm_trace=[],
    )
    engine = _FakeEngine(conn, reflect_result)
    service = SessionService(cast(MemoryEngine, engine))

    monkeypatch.setattr(svc_mod, "_thoughts_numbered", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc_mod, "_recent_thoughts", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_record", AsyncMock())

    moment = W.Moment(trigger=trigger, text=text, recent=[])
    await service._check("bank-1", "sess-1", moment, state, RequestContext())

    assert engine.reflect_calls[0]["_stuck"] is expected_stuck
    assert engine.reflect_calls[0]["_prior_memory_ids"] == ["m1"]
