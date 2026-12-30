"""Tests for reflect budget propagation, low-budget reranker capping, and shared query embeddings.

Covers:
1. ``tool_search_observations`` and ``tool_recall`` forwarding ``budget`` and ``_query_embedding``
   to ``recall_async``.
2. ``reflect_async`` forwarding ``effective_budget`` to internal recall tools, and ``recall_async``
   resolving ``thinking_budget`` and ``reranker_max_candidates`` accordingly (100 for ``Budget.LOW``,
   300 for ``Budget.MID`` and ``Budget.HIGH`` by default, and honoring ``HINDSIGHT_API_RERANKER_MAX_CANDIDATES_LOW``).
3. Per-reflect in-flight query-embedding coalescing across concurrent ``search_mental_models``,
   ``search_observations``, and ``recall`` calls in a parallel round, query sanitization/truncation
   prior to shared embedding lookup, cache isolation, failure eviction, waiter cancellation
   (``asyncio.shield``), and unfinished-task cleanup when ``reflect_async`` ends or times out.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, Field

from hindsight_api.config import (
    ENV_RECALL_MAX_QUERY_TOKENS,
    ENV_RERANKER_MAX_CANDIDATES,
    ENV_RERANKER_MAX_CANDIDATES_HIGH,
    ENV_RERANKER_MAX_CANDIDATES_LOW,
    ENV_RERANKER_MAX_CANDIDATES_MID,
    HindsightConfig,
)
from hindsight_api.engine import memory_engine
from hindsight_api.engine.memories import ReflectFreshness
from hindsight_api.engine.memory_engine import DirectivePage, MemoryEngine
from hindsight_api.engine.reflect.models import ReflectAgentResult
from hindsight_api.engine.reflect.tools import tool_recall, tool_search_observations
from hindsight_api.engine.response_models import Budget, RecallResult
from hindsight_api.models import RequestContext


class _FakeMentalModelSearchResult(BaseModel):
    """Typed fake result matching the ``tool_search_mental_models`` contract."""

    mental_models: list[dict[str, Any]] = Field(default_factory=list)


class _FakeObservationSearchResult(BaseModel):
    """Typed fake result matching the ``tool_search_observations`` contract."""

    observations: list[dict[str, Any]] = Field(default_factory=list)


class _FakeRecallToolResult(BaseModel):
    """Typed fake result matching the ``tool_recall`` contract."""

    memories: list[dict[str, Any]] = Field(default_factory=list)
    chunks: dict[str, Any] = Field(default_factory=dict)


@dataclass
class _ObservedToolEmbeddings:
    """Captured query embeddings passed to each reflect retrieval tool."""

    mental_models: list[float] | None = None
    observations: list[float] | None = None
    recall: list[float] | None = None


@dataclass(frozen=True)
class _EmbedCall:
    """One recorded invocation of ``generate_embeddings_batch``."""

    texts: tuple[str, ...]
    input_type: str


def _make_stub_reflect_engine() -> MemoryEngine:
    """Build a lightweight MemoryEngine stub without requiring local-ml extras."""
    eng = MemoryEngine.__new__(MemoryEngine)
    eng._operation_validator = None
    eng._reflect_llm_config = SimpleNamespace(
        provider="mock",
        model="mock-model",
        supports_vision=lambda: False,
        with_config=lambda *_a, **_kw: SimpleNamespace(
            provider="mock",
            model="mock-model",
            supports_vision=lambda: False,
        ),
    )
    eng._llm_for_reflect_operation = lambda _op: eng._reflect_llm_config  # type: ignore[method-assign]
    eng._reflect_decision_model = lambda: None  # type: ignore[method-assign]
    eng._authenticate_tenant = AsyncMock()  # type: ignore[method-assign]
    eng._tag_scope = AsyncMock(return_value=None)  # type: ignore[method-assign]
    eng._resolve_fuzzy_tag_groups = AsyncMock(side_effect=lambda _bank_id, tg: tg)  # type: ignore[method-assign]
    eng.ensure_bank_profile = AsyncMock(return_value={"name": "Test", "mission": ""})  # type: ignore[method-assign]
    eng._reflect_freshness = AsyncMock(  # type: ignore[method-assign]
        return_value=ReflectFreshness(pending=0, last_memory_write_at=None)
    )
    eng.list_directives = AsyncMock(return_value=DirectivePage(items=[], total=0))  # type: ignore[method-assign]
    eng._config_resolver = SimpleNamespace(
        resolve_full_config=AsyncMock(
            return_value=SimpleNamespace(
                llm_gemini_safety_settings=None,
                reflect_use_decision_model=False,
                mental_model_refresh_use_decision_model=False,
                enable_text_search=True,
                timezone=None,
            )
        ),
        get_bank_config=AsyncMock(return_value={}),
    )

    @asynccontextmanager
    async def acquire() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(fetchval=AsyncMock(return_value=1))

    eng._get_backend = AsyncMock(return_value=SimpleNamespace(acquire=acquire))  # type: ignore[method-assign]
    eng._search_semaphore = asyncio.Semaphore(4)
    eng._initialized = True
    eng._read_backend = object()
    eng.embeddings = object()
    eng.query_analyzer = object()
    eng._require_bank_exists = AsyncMock()  # type: ignore[method-assign]
    return eng


# ---------------------------------------------------------------------------
# 1. Tool-level forwarding: tool_search_observations & tool_recall
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tool_search_observations_forwards_budget_and_query_embedding() -> None:
    engine = MagicMock()
    engine.recall_async = AsyncMock(return_value=RecallResult(results=[], source_facts={}))
    vec = [0.25, 0.5, 0.75]

    await tool_search_observations(
        engine,
        "bank-1",
        "deployment history",
        RequestContext(),
        budget=Budget.LOW,
        _query_embedding=vec,
    )

    engine.recall_async.assert_called_once()
    kwargs = engine.recall_async.call_args.kwargs
    assert kwargs["budget"] is Budget.LOW
    assert kwargs["_query_embedding"] is vec


@pytest.mark.asyncio
async def test_tool_recall_forwards_budget_and_query_embedding() -> None:
    engine = MagicMock()
    engine.recall_async = AsyncMock(return_value=RecallResult(results=[], chunks={}))
    vec = [0.1, 0.2, 0.3]

    await tool_recall(
        engine,
        "bank-1",
        "deployment history",
        RequestContext(),
        budget=Budget.HIGH,
        _query_embedding=vec,
    )

    engine.recall_async.assert_called_once()
    kwargs = engine.recall_async.call_args.kwargs
    assert kwargs["budget"] is Budget.HIGH
    assert kwargs["_query_embedding"] is vec


# ---------------------------------------------------------------------------
# 2. Budget propagation from reflect_async -> tools -> recall_async
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget", "expected_thinking_budget", "expected_reranker_cap"),
    [
        (Budget.LOW, 100, 100),
        (Budget.MID, 300, 300),
        (Budget.HIGH, 1000, 300),
    ],
)
async def test_reflect_budget_propagates_to_recall_thinking_budget_and_reranker_cap(
    monkeypatch: pytest.MonkeyPatch,
    budget: Budget,
    expected_thinking_budget: int,
    expected_reranker_cap: int,
) -> None:
    """reflect_async forwards effective_budget through both tools into recall_async."""
    for var in (
        ENV_RERANKER_MAX_CANDIDATES,
        ENV_RERANKER_MAX_CANDIDATES_LOW,
        ENV_RERANKER_MAX_CANDIDATES_MID,
        ENV_RERANKER_MAX_CANDIDATES_HIGH,
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = HindsightConfig.from_env()
    monkeypatch.setattr(memory_engine, "get_config", lambda: cfg)

    eng = _make_stub_reflect_engine()
    captured_requests: list[memory_engine.SearchRequest] = []

    async def fake_search_with_retries(request: memory_engine.SearchRequest) -> RecallResult:
        captured_requests.append(request)
        return RecallResult(results=[], chunks={}, source_facts={})

    eng._search_with_retries = fake_search_with_retries  # type: ignore[method-assign]

    async def fake_embed(_backend: Any, texts: list[str], input_type: str = "document") -> list[list[float]]:
        assert input_type == "query"
        return [[0.5, 0.25] for _ in texts]

    monkeypatch.setattr("hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch", fake_embed)

    async def fake_run_reflect_agent(**kwargs: Any) -> ReflectAgentResult:
        await asyncio.gather(
            kwargs["search_observations_fn"]("shared query", 5000),
            kwargs["recall_fn"]("shared query", 2048, 1000),
        )
        return ReflectAgentResult(text="done")

    monkeypatch.setattr(memory_engine, "run_reflect_agent", fake_run_reflect_agent)

    await eng.reflect_async(
        bank_id="bank-1",
        query="shared query",
        budget=budget,
        request_context=RequestContext(),
        exclude_mental_models=True,
    )

    assert len(captured_requests) == 2
    for req in captured_requests:
        assert req.thinking_budget == expected_thinking_budget
        assert req.reranker_max_candidates == expected_reranker_cap
        assert req.query_embedding == [0.5, 0.25]


@pytest.mark.asyncio
async def test_reflect_low_budget_respects_reranker_max_candidates_low_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HINDSIGHT_API_RERANKER_MAX_CANDIDATES_LOW overrides the 100-candidate default inside reflect."""
    for var in (
        ENV_RERANKER_MAX_CANDIDATES,
        ENV_RERANKER_MAX_CANDIDATES_MID,
        ENV_RERANKER_MAX_CANDIDATES_HIGH,
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(ENV_RERANKER_MAX_CANDIDATES_LOW, "42")
    cfg = HindsightConfig.from_env()
    monkeypatch.setattr(memory_engine, "get_config", lambda: cfg)

    eng = _make_stub_reflect_engine()
    captured_requests: list[memory_engine.SearchRequest] = []

    async def fake_search_with_retries(request: memory_engine.SearchRequest) -> RecallResult:
        captured_requests.append(request)
        return RecallResult(results=[], chunks={}, source_facts={})

    eng._search_with_retries = fake_search_with_retries  # type: ignore[method-assign]
    monkeypatch.setattr(
        "hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch",
        AsyncMock(return_value=[[0.1, 0.2]]),
    )

    async def fake_run_reflect_agent(**kwargs: Any) -> ReflectAgentResult:
        await kwargs["recall_fn"]("q", 2048, 1000)
        return ReflectAgentResult(text="done")

    monkeypatch.setattr(memory_engine, "run_reflect_agent", fake_run_reflect_agent)

    await eng.reflect_async(
        bank_id="bank-1",
        query="q",
        budget=Budget.LOW,
        request_context=RequestContext(),
        exclude_mental_models=True,
    )

    assert len(captured_requests) == 1
    assert captured_requests[0].thinking_budget == 100
    assert captured_requests[0].reranker_max_candidates == 42


# ---------------------------------------------------------------------------
# 3. Shared per-reflect query-embedding cache (coalescing, prep, isolation, cancellation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parallel_round_coalesces_query_embedding_across_all_three_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent search_observations, recall, and search_mental_models on the same query embed once."""
    eng = _make_stub_reflect_engine()

    embed_calls: list[_EmbedCall] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_embed(_backend: Any, texts: list[str], input_type: str = "document") -> list[list[float]]:
        embed_calls.append(_EmbedCall(texts=tuple(texts), input_type=input_type))
        started.set()
        await release.wait()
        return [[0.42, 0.84] for _ in texts]

    monkeypatch.setattr("hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch", slow_embed)

    observed = _ObservedToolEmbeddings()

    async def fake_tool_search_mental_models(
        _engine: Any,
        _conn: Any,
        _bank_id: str,
        _query: str,
        query_embedding: list[float],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        observed.mental_models = query_embedding
        return _FakeMentalModelSearchResult().model_dump()

    async def fake_tool_search_observations(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.observations = kwargs.get("_query_embedding")
        return _FakeObservationSearchResult().model_dump()

    async def fake_tool_recall(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.recall = kwargs.get("_query_embedding")
        return _FakeRecallToolResult().model_dump()

    monkeypatch.setattr(memory_engine, "tool_search_mental_models", fake_tool_search_mental_models)
    monkeypatch.setattr(memory_engine, "tool_search_observations", fake_tool_search_observations)
    monkeypatch.setattr(memory_engine, "tool_recall", fake_tool_recall)

    async def fake_run_reflect_agent(**kwargs: Any) -> ReflectAgentResult:
        round_task = asyncio.gather(
            kwargs["search_mental_models_fn"]("same query", 5),
            kwargs["search_observations_fn"]("same query", 5000),
            kwargs["recall_fn"]("same query", 2048, 1000),
        )
        await started.wait()
        # Give all three coroutines a chance to hit _get_query_embedding while the first call is in-flight.
        await asyncio.sleep(0)
        release.set()
        await round_task
        return ReflectAgentResult(text="done")

    monkeypatch.setattr(memory_engine, "run_reflect_agent", fake_run_reflect_agent)

    await eng.reflect_async(
        bank_id="bank-1",
        query="same query",
        budget=Budget.LOW,
        request_context=RequestContext(),
    )

    assert embed_calls == [_EmbedCall(texts=("same query",), input_type="query")]
    assert observed == _ObservedToolEmbeddings(
        mental_models=[0.42, 0.84],
        observations=[0.42, 0.84],
        recall=[0.42, 0.84],
    )


@pytest.mark.asyncio
async def test_long_and_unsanitized_recall_queries_prepare_before_shared_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """search_observations_fn and recall_fn sanitize and truncate before embedding so vector and text match."""
    monkeypatch.setenv(ENV_RECALL_MAX_QUERY_TOKENS, "8")
    cfg = HindsightConfig.from_env()
    monkeypatch.setattr(memory_engine, "get_config", lambda: cfg)

    eng = _make_stub_reflect_engine()
    embedded_texts: list[str] = []
    captured_requests: list[memory_engine.SearchRequest] = []

    async def fake_embed(_backend: Any, texts: list[str], input_type: str = "document") -> list[list[float]]:
        assert input_type == "query"
        embedded_texts.extend(texts)
        return [[float(len(t)), 1.0] for t in texts]

    async def fake_search_with_retries(request: memory_engine.SearchRequest) -> RecallResult:
        captured_requests.append(request)
        return RecallResult(results=[], chunks={}, source_facts={})

    eng._search_with_retries = fake_search_with_retries  # type: ignore[method-assign]
    monkeypatch.setattr("hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch", fake_embed)

    long_raw_query = "alpha\ud800 " + " ".join(f"token{i}" for i in range(40))

    async def fake_run_reflect_agent(**kwargs: Any) -> ReflectAgentResult:
        await asyncio.gather(
            kwargs["search_observations_fn"](long_raw_query, 5000),
            kwargs["recall_fn"](long_raw_query, 2048, 1000),
        )
        return ReflectAgentResult(text="done")

    monkeypatch.setattr(memory_engine, "run_reflect_agent", fake_run_reflect_agent)

    await eng.reflect_async(
        bank_id="bank-1",
        query="short",
        budget=Budget.LOW,
        request_context=RequestContext(),
        exclude_mental_models=True,
    )

    assert len(embedded_texts) == 1
    embedded_query = embedded_texts[0]
    assert "\ud800" not in embedded_query
    assert len(embedded_query) < len(long_raw_query)

    assert len(captured_requests) == 2
    for req in captured_requests:
        assert req.query == embedded_query
        assert req.query_embedding == [float(len(embedded_query)), 1.0]


@pytest.mark.asyncio
async def test_query_embedding_cache_is_scoped_per_reflect_and_distinguishes_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinct queries embed separately, and separate reflect_async calls do not share cache state."""
    eng = _make_stub_reflect_engine()
    embed_calls: list[str] = []

    async def fake_embed(_backend: Any, texts: list[str], input_type: str = "document") -> list[list[float]]:
        assert input_type == "query"
        embed_calls.extend(texts)
        return [[float(len(t))] for t in texts]

    monkeypatch.setattr("hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch", fake_embed)
    monkeypatch.setattr(
        memory_engine,
        "tool_search_observations",
        AsyncMock(return_value=_FakeObservationSearchResult().model_dump()),
    )
    monkeypatch.setattr(
        memory_engine,
        "tool_recall",
        AsyncMock(return_value=_FakeRecallToolResult().model_dump()),
    )

    async def fake_run_reflect_agent(**kwargs: Any) -> ReflectAgentResult:
        await asyncio.gather(
            kwargs["search_observations_fn"]("alpha", 5000),
            kwargs["recall_fn"]("alpha", 2048, 1000),
            kwargs["recall_fn"]("beta", 2048, 1000),
        )
        return ReflectAgentResult(text="done")

    monkeypatch.setattr(memory_engine, "run_reflect_agent", fake_run_reflect_agent)

    await eng.reflect_async(
        bank_id="bank-1", query="alpha", budget=Budget.LOW, request_context=RequestContext(), exclude_mental_models=True
    )
    assert sorted(embed_calls) == ["alpha", "beta"]

    # Second reflect_async invocation must NOT reuse the first reflect's cache.
    await eng.reflect_async(
        bank_id="bank-1", query="alpha", budget=Budget.LOW, request_context=RequestContext(), exclude_mental_models=True
    )
    assert embed_calls.count("alpha") == 2
    assert embed_calls.count("beta") == 2


@pytest.mark.asyncio
async def test_failed_query_embedding_is_evicted_so_retry_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient embedder failure is evicted from the per-reflect cache so a retry succeeds."""
    eng = _make_stub_reflect_engine()
    attempts = 0

    async def flaky_embed(_backend: Any, texts: list[str], input_type: str = "document") -> list[list[float]]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient embedding failure")
        return [[0.9, 0.1] for _ in texts]

    monkeypatch.setattr("hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch", flaky_embed)
    captured: list[list[float] | None] = []

    async def fake_tool_recall(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs.get("_query_embedding"))
        return _FakeRecallToolResult().model_dump()

    monkeypatch.setattr(memory_engine, "tool_recall", fake_tool_recall)

    async def fake_run_reflect_agent(**kwargs: Any) -> ReflectAgentResult:
        with pytest.raises(RuntimeError, match="transient embedding failure"):
            await kwargs["recall_fn"]("retry-me", 2048, 1000)
        await kwargs["recall_fn"]("retry-me", 2048, 1000)
        return ReflectAgentResult(text="done")

    monkeypatch.setattr(memory_engine, "run_reflect_agent", fake_run_reflect_agent)

    await eng.reflect_async(
        bank_id="bank-1",
        query="retry-me",
        budget=Budget.LOW,
        request_context=RequestContext(),
        exclude_mental_models=True,
    )

    assert attempts == 2
    assert captured == [[0.9, 0.1]]


@pytest.mark.asyncio
async def test_cancelling_one_waiter_preserves_other_waiters_shared_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling one concurrent waiter leaves the shielded shared embedding task alive for siblings."""
    eng = _make_stub_reflect_engine()
    embed_calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_embed(_backend: Any, texts: list[str], input_type: str = "document") -> list[list[float]]:
        nonlocal embed_calls
        embed_calls += 1
        started.set()
        await release.wait()
        return [[0.33, 0.66] for _ in texts]

    monkeypatch.setattr("hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch", slow_embed)

    observed = _ObservedToolEmbeddings()

    async def fake_tool_search_observations(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.observations = kwargs.get("_query_embedding")
        return _FakeObservationSearchResult().model_dump()

    async def fake_tool_recall(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        observed.recall = kwargs.get("_query_embedding")
        return _FakeRecallToolResult().model_dump()

    monkeypatch.setattr(memory_engine, "tool_search_observations", fake_tool_search_observations)
    monkeypatch.setattr(memory_engine, "tool_recall", fake_tool_recall)

    async def fake_run_reflect_agent(**kwargs: Any) -> ReflectAgentResult:
        waiter_1: asyncio.Task[dict[str, Any]] = asyncio.create_task(
            kwargs["search_observations_fn"]("shared-cancel", 5000)
        )
        waiter_2: asyncio.Task[dict[str, Any]] = asyncio.create_task(kwargs["recall_fn"]("shared-cancel", 2048, 1000))
        await started.wait()
        # Let waiter_2 attach to the same in-flight task before cancelling waiter_1.
        await asyncio.sleep(0)
        waiter_1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter_1
        release.set()
        await waiter_2
        return ReflectAgentResult(text="done")

    monkeypatch.setattr(memory_engine, "run_reflect_agent", fake_run_reflect_agent)

    await eng.reflect_async(
        bank_id="bank-1",
        query="shared-cancel",
        budget=Budget.LOW,
        request_context=RequestContext(),
        exclude_mental_models=True,
    )

    assert embed_calls == 1
    assert observed.observations is None
    assert observed.recall == [0.33, 0.66]


@pytest.mark.asyncio
async def test_reflect_timeout_cancels_unfinished_embedding_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When reflect_async times out, its finally block cancels unfinished shared embedding tasks."""
    eng = _make_stub_reflect_engine()
    started = asyncio.Event()
    embed_cancelled = asyncio.Event()
    bg_waiter: asyncio.Task[dict[str, Any]] | None = None

    async def hanging_embed(_backend: Any, texts: list[str], input_type: str = "document") -> list[list[float]]:
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            embed_cancelled.set()
            raise
        return [[0.0] for _ in texts]

    monkeypatch.setattr("hindsight_api.engine.retain.embedding_utils.generate_embeddings_batch", hanging_embed)
    monkeypatch.setattr(
        memory_engine,
        "tool_recall",
        AsyncMock(return_value=_FakeRecallToolResult().model_dump()),
    )

    async def fake_run_reflect_agent(**kwargs: Any) -> ReflectAgentResult:
        nonlocal bg_waiter
        bg_waiter = asyncio.create_task(kwargs["recall_fn"]("slow-timeout", 2048, 1000))
        await started.wait()
        # Simulate reflect_async hitting its wall-clock timeout while embedding is still in flight.
        raise asyncio.TimeoutError

    monkeypatch.setattr(memory_engine, "run_reflect_agent", fake_run_reflect_agent)

    with pytest.raises(TimeoutError, match="Reflect operation timed out"):
        await eng.reflect_async(
            bank_id="bank-1",
            query="slow-timeout",
            budget=Budget.LOW,
            request_context=RequestContext(),
            exclude_mental_models=True,
        )

    # Yield to the loop so the cancelled embedding task runs its CancelledError handler.
    await asyncio.sleep(0)
    assert embed_cancelled.is_set()

    if bg_waiter is not None:
        if not bg_waiter.done():
            bg_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await bg_waiter
