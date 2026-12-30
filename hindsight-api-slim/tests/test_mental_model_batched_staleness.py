"""Regression tests verifying O(1) SQL queries for batched mental model staleness and retraction checks.

Covers all three refresh-trigger workflows:
1. ``MemoryEngine._submit_refreshes_for_retracted_grounding`` (delete/curation paths)
2. ``_trigger_mental_model_refreshes`` (consolidation completion hook)
3. ``MaintenanceLoop._run_scheduled_mm_refresh`` (scheduled cron refresh loop)

Plus unit tests for ``_models_with_retracted_grounding`` chunking, Oracle vs PostgreSQL
grounding projection, and case-insensitive UUID matching.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from hindsight_api.engine.consolidation.consolidator import _trigger_mental_model_refreshes
from hindsight_api.engine.db import DatabaseConnection
from hindsight_api.engine.maintenance import MaintenanceLoop
from hindsight_api.engine.memory_engine import (
    MemoryEngine,
    _extract_based_on_fact_ids,
    _mental_model_based_on_select_expr,
)
from hindsight_api.models import RequestContext

pytestmark = pytest.mark.xdist_group("mental_model_scheduled_refresh")


@dataclass
class _DbCallCounts:
    """Tracks DB connection acquisitions and SQL query executions."""

    acquires: int = 0
    queries: int = 0


class _CountingConn:
    """Proxy over a DB connection that counts every SQL query executed."""

    def __init__(self, conn: Any, counter: _DbCallCounts) -> None:
        self._conn = conn
        self._counter = counter

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def fetch(self, *args: Any, **kwargs: Any) -> Any:
        self._counter.queries += 1
        return await self._conn.fetch(*args, **kwargs)

    async def fetchrow(self, *args: Any, **kwargs: Any) -> Any:
        self._counter.queries += 1
        return await self._conn.fetchrow(*args, **kwargs)

    async def fetchval(self, *args: Any, **kwargs: Any) -> Any:
        self._counter.queries += 1
        return await self._conn.fetchval(*args, **kwargs)

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        self._counter.queries += 1
        return await self._conn.execute(*args, **kwargs)


@asynccontextmanager
async def _count_db_calls(memory: MemoryEngine) -> AsyncIterator[_DbCallCounts]:
    """Instrument ``memory._backend.acquire`` to count connection acquisitions and SQL queries."""
    counter = _DbCallCounts()
    backend = memory._backend
    orig_acquire = backend.acquire

    @asynccontextmanager
    async def _counting_acquire(*args: Any, **kwargs: Any) -> AsyncIterator[_CountingConn]:
        counter.acquires += 1
        async with orig_acquire(*args, **kwargs) as conn:
            yield _CountingConn(conn, counter)

    backend.acquire = _counting_acquire  # type: ignore[method-assign]
    try:
        yield counter
    finally:
        backend.acquire = orig_acquire  # type: ignore[method-assign]


async def _make_bank(memory: MemoryEngine, request_context: RequestContext) -> str:
    bank_id = f"mmbatch-{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id=bank_id, request_context=request_context)
    return bank_id


async def _insert_memory(
    conn: Any,
    bank_id: str,
    *,
    tags: list[str] | None = None,
    age: str = "2 days",
) -> str:
    fid = uuid.uuid4()
    await conn.execute(
        f"INSERT INTO memory_units (id, bank_id, text, fact_type, tags, created_at, updated_at, consolidated_at) "
        f"VALUES ($1, $2, 'fact', 'world', $3, now() - INTERVAL '{age}', now() - INTERVAL '{age}', now() - INTERVAL '{age}')",
        fid,
        bank_id,
        tags or [],
    )
    return str(fid)


async def _insert_mm(
    conn: Any,
    bank_id: str,
    *,
    tags: list[str] | None = None,
    trigger: dict[str, Any],
    cited_ids: list[str] | None = None,
    last_refreshed_offset: str = "1 day",
) -> str:
    mm_id = f"mm-{uuid.uuid4().hex}"
    rr: dict[str, Any] = {
        "text": "synthesized content",
        "based_on": {"world": [{"id": fid, "text": f"fact {fid}"} for fid in (cited_ids or [])]},
    }
    await conn.execute(
        f"""
        INSERT INTO mental_models
          (id, bank_id, subtype, name, source_query, content, tags, trigger,
           reflect_response, last_refreshed_at, last_memory_seen_at)
        VALUES ($1, $2, 'pinned', $3, 'query', 'body', $4, $5::jsonb,
                $6::jsonb, now() - INTERVAL '{last_refreshed_offset}', now() - INTERVAL '{last_refreshed_offset}')
        """,
        mm_id,
        bank_id,
        f"Model {mm_id[:8]}",
        tags or [],
        json.dumps(trigger),
        json.dumps(rr),
    )
    return mm_id


# ---------------------------------------------------------------------------
# Unit tests: dialect projection, extraction, chunking, case-insensitive UUIDs
# ---------------------------------------------------------------------------


def test_based_on_select_expr_dialect_compatibility() -> None:
    pg_conn = SimpleNamespace(backend_type="postgresql")
    oracle_conn = SimpleNamespace(backend_type="oracle")
    plain_conn = SimpleNamespace()

    assert _mental_model_based_on_select_expr(pg_conn) == "reflect_response->'based_on' AS based_on"
    assert _mental_model_based_on_select_expr(plain_conn) == "reflect_response->'based_on' AS based_on"
    assert _mental_model_based_on_select_expr(oracle_conn) == "reflect_response"


def test_extract_based_on_fact_ids_handles_pg_projection_and_oracle_full_blob() -> None:
    f1, f2, mm_ref = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    based_on = {
        "world": [{"id": f1, "text": "a"}],
        "observation": [{"id": f2, "text": "b"}],
        "mental-models": [{"id": mm_ref, "text": "ignored non-memory type"}],
    }

    # PostgreSQL projected column (dict or JSON string)
    assert _extract_based_on_fact_ids({"id": "m1", "based_on": based_on}) == [f1, f2]
    assert _extract_based_on_fact_ids({"id": "m1", "based_on": json.dumps(based_on)}) == [f1, f2]
    assert _extract_based_on_fact_ids({"id": "m1", "based_on": None}) == []
    assert _extract_based_on_fact_ids({"id": "m1", "based_on": "{bad json"}) == []

    # Oracle / full reflect_response column (dict or JSON string)
    rr = {"text": "summary", "based_on": based_on}
    assert _extract_based_on_fact_ids({"id": "m2", "reflect_response": rr}) == [f1, f2]
    assert _extract_based_on_fact_ids({"id": "m2", "reflect_response": json.dumps(rr)}) == [f1, f2]
    assert _extract_based_on_fact_ids({"id": "m2", "reflect_response": None}) == []
    assert _extract_based_on_fact_ids({"id": "m3"}) == []


@pytest.mark.asyncio
async def test_models_with_retracted_grounding_chunks_large_id_unions_and_normalizes_case() -> None:
    """Chunking prevents hitting driver bind limits and uppercase UUIDs match lowercase DB IDs."""
    engine = MemoryEngine.__new__(MemoryEngine)

    live_uuids = [str(uuid.uuid4()) for _ in range(5)]
    missing_uuid = str(uuid.uuid4())
    rows = [
        {"id": "mm-intact-upper", "based_on": {"world": [{"id": live_uuids[0].upper()}, {"id": live_uuids[1]}]}},
        {"id": "mm-intact-shared", "based_on": {"world": [{"id": live_uuids[1]}, {"id": live_uuids[2]}]}},
        {"id": "mm-retracted", "based_on": {"world": [{"id": live_uuids[3]}, {"id": missing_uuid}]}},
        {"id": "mm-intact-tail", "based_on": {"experience": [{"id": live_uuids[4]}]}},
        {"id": "mm-empty", "based_on": None},
    ]

    live_set_lower = {u.lower() for u in live_uuids}
    chunk_sizes_seen: list[int] = []

    async def _fake_live_memory_ids(*, conn: Any, fq_table: Any, bank_id: str, unit_ids: Sequence[str]) -> set[str]:
        chunk_sizes_seen.append(len(unit_ids))
        return {u.lower() for u in unit_ids if u.lower() in live_set_lower}

    fake_memories = SimpleNamespace(live_memory_ids=AsyncMock(side_effect=_fake_live_memory_ids))
    with patch("hindsight_api.engine.memories.get_memories", return_value=fake_memories):
        retracted = await engine._models_with_retracted_grounding(
            conn=cast(DatabaseConnection, SimpleNamespace()),
            bank_id="bank-1",
            rows=rows,
            chunk_size=2,
        )

    assert retracted == {"mm-retracted"}
    # 6 unique cited IDs across 4 citing models -> 3 chunks of size 2
    assert chunk_sizes_seen == [2, 2, 2]


# ---------------------------------------------------------------------------
# End-to-end PostgreSQL regression tests: O(1) SQL queries per bank
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_retracted_grounding_sweep_uses_constant_queries(
    memory: MemoryEngine, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_submit_refreshes_for_retracted_grounding runs O(1) SQL queries for M=50 models."""
    bank_id = await _make_bank(memory, request_context)
    try:
        expected_affected: set[str] = set()
        async with memory._pool.acquire() as conn:
            live_ids = [await _insert_memory(conn, bank_id) for _ in range(10)]
            missing_ids = [str(uuid.uuid4()) for _ in range(10)]

            for i in range(50):
                cited = [live_ids[i % len(live_ids)], live_ids[(i + 1) % len(live_ids)]]
                is_retracted = i % 5 == 0
                if is_retracted:
                    cited.append(missing_ids[i // 5])
                mm_id = await _insert_mm(
                    conn,
                    bank_id,
                    trigger={"refresh_after_consolidation": True},
                    cited_ids=cited,
                )
                if is_retracted:
                    expected_affected.add(mm_id)

        submitted: list[str] = []

        async def _record_submit(
            *,
            bank_id: str,
            mental_model_id: str,
            request_context: RequestContext,
            skip_if_in_flight: bool = False,
            **kwargs: Any,
        ) -> dict[str, str]:
            assert skip_if_in_flight is True
            submitted.append(mental_model_id)
            return {"operation_id": str(uuid.uuid4())}

        monkeypatch.setattr(memory, "submit_async_refresh_mental_model", _record_submit)

        async with _count_db_calls(memory) as counts:
            n = await memory._submit_refreshes_for_retracted_grounding(bank_id, request_context=request_context)

        assert n == len(expected_affected) == 10
        assert set(submitted) == expected_affected
        assert counts.acquires == 1
        # 1 pending-consolidation check + 1 mental_models SELECT + 1 live_memory_ids query = 3
        assert counts.queries <= 4, f"Expected O(1) queries for M=50, got {counts.queries}"
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_consolidation_refresh_trigger_uses_constant_queries(
    memory: MemoryEngine, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_trigger_mental_model_refreshes runs O(1) SQL queries for N=25 in-scope + K=25 out-of-scope models."""
    bank_id = await _make_bank(memory, request_context)
    try:
        expected_refreshed: set[str] = set()
        gamma_ids: set[str] = set()
        async with memory._pool.acquire() as conn:
            live_id = await _insert_memory(conn, bank_id, tags=["alpha"], age="2 days")
            # New fact in "alpha" scope (makes alpha models forward-stale)
            await _insert_memory(conn, bank_id, tags=["alpha"], age="1 second")

            # N = 25 in-scope models (15 tagged ["alpha"] forward-stale, 10 tagged ["alpha", "gamma"]
            # with default all_strict that overlap consolidated_tags=["alpha"] to pass the SQL prefilter
            # but have no newer memory carrying both tags -> non_stale_candidates, where 5 are
            # fresh-retracted and 5 are fresh-intact)
            for i in range(15):
                mm_id = await _insert_mm(
                    conn,
                    bank_id,
                    tags=["alpha"],
                    trigger={"refresh_after_consolidation": True},
                    cited_ids=[live_id],
                )
                expected_refreshed.add(mm_id)

            for i in range(10):
                is_retracted = i < 5
                mm_id = await _insert_mm(
                    conn,
                    bank_id,
                    tags=["alpha", "gamma"],
                    trigger={"refresh_after_consolidation": True},
                    cited_ids=[live_id, str(uuid.uuid4())] if is_retracted else [live_id],
                )
                gamma_ids.add(mm_id)
                if is_retracted:
                    expected_refreshed.add(mm_id)

            # K = 25 out-of-scope models (tagged ["beta"], skipped by SQL prefilter for consolidated_tags=["alpha"]):
            # 5 cite a retracted memory and must still be refreshed; 20 are intact and must be skipped.
            for i in range(25):
                is_retracted = i < 5
                mm_id = await _insert_mm(
                    conn,
                    bank_id,
                    tags=["beta"],
                    trigger={"refresh_after_consolidation": True},
                    cited_ids=[live_id, str(uuid.uuid4())] if is_retracted else [live_id],
                )
                if is_retracted:
                    expected_refreshed.add(mm_id)

        submitted: list[str] = []
        checked_candidate_ids: set[str] = set()
        real_are_stale = memory.compute_mental_models_are_stale

        async def _spy_are_stale(
            conn: Any, bank_id: str, scopes: dict[str, Any], *, watermark: Any = None
        ) -> dict[str, bool]:
            checked_candidate_ids.update(scopes.keys())
            return await real_are_stale(conn, bank_id, scopes, watermark=watermark)

        async def _record_submit(
            *,
            bank_id: str,
            mental_model_id: str,
            request_context: RequestContext,
            skip_if_in_flight: bool = False,
            automatic: bool = False,
        ) -> dict[str, str]:
            submitted.append(mental_model_id)
            return {"operation_id": str(uuid.uuid4())}

        monkeypatch.setattr(memory, "compute_mental_models_are_stale", _spy_are_stale)
        monkeypatch.setattr(memory, "submit_async_refresh_mental_model", _record_submit)

        async with _count_db_calls(memory) as counts:
            n = await _trigger_mental_model_refreshes(
                memory_engine=memory,
                bank_id=bank_id,
                request_context=request_context,
                consolidated_tags=["alpha"],
            )

        # Verify gamma models actually passed the SQL prefilter and entered non_stale_candidates
        assert gamma_ids <= checked_candidate_ids
        assert len(checked_candidate_ids) == 25
        assert n == len(expected_refreshed) == 25
        assert set(submitted) == expected_refreshed
        assert counts.acquires == 1
        # 1 candidates SELECT + 1 watermark + 1 any_memory_updated_since_batch + 1 all-auto SELECT + 1 live_memory_ids = 5
        assert counts.queries <= 7, f"Expected O(1) queries for N=25+K=25, got {counts.queries}"
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_scheduled_mm_refresh_batches_per_bank_and_isolates_errors(
    memory: MemoryEngine, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MaintenanceLoop._run_scheduled_mm_refresh acquires 1 connection per due bank,
    runs O(1) staleness + retraction queries for D=50 models, and isolates per-model submit errors."""
    bank_id = await _make_bank(memory, request_context)
    try:
        expected_stale: set[str] = set()
        failing_mm_id: str | None = None

        async with memory._pool.acquire() as conn:
            live_id = await _insert_memory(conn, bank_id, tags=["alpha"], age="2 days")
            # Fresh fact in "alpha" scope (only alpha models are forward-stale)
            await _insert_memory(conn, bank_id, tags=["alpha"], age="1 second")

            # D = 50 due non-full models on one bank:
            # - 20 tagged ["alpha"] (forward-stale)
            # - 10 tagged ["beta"] citing a retracted fact (retraction-stale)
            # - 20 tagged ["beta"] citing only live facts (fresh -> skipped)
            for i in range(20):
                mm_id = await _insert_mm(
                    conn,
                    bank_id,
                    tags=["alpha"],
                    trigger={"refresh_after_consolidation": False, "refresh_cron": "*/5 * * * *"},
                    cited_ids=[live_id],
                )
                expected_stale.add(mm_id)
                if i == 0:
                    failing_mm_id = mm_id

            for i in range(30):
                is_retracted = i < 10
                mm_id = await _insert_mm(
                    conn,
                    bank_id,
                    tags=["beta"],
                    trigger={"refresh_after_consolidation": False, "refresh_cron": "*/5 * * * *"},
                    cited_ids=[live_id, str(uuid.uuid4())] if is_retracted else [live_id],
                )
                if is_retracted:
                    expected_stale.add(mm_id)

        submitted: list[str] = []

        async def _record_submit(
            *,
            bank_id: str,
            mental_model_id: str,
            request_context: RequestContext,
            skip_if_in_flight: bool = False,
            automatic: bool = False,
            mode: str | None = None,
        ) -> dict[str, str]:
            if mental_model_id == failing_mm_id:
                raise RuntimeError("simulated transient submit failure")
            submitted.append(mental_model_id)
            return {"operation_id": str(uuid.uuid4())}

        monkeypatch.setattr(memory, "submit_async_refresh_mental_model", _record_submit)

        async with _count_db_calls(memory) as counts:
            await MaintenanceLoop(memory)._run_scheduled_mm_refresh()

        assert failing_mm_id is not None
        assert failing_mm_id not in submitted
        # Exactly the 29 other stale/retracted models in this bank were submitted (20 fresh models skipped)
        assert expected_stale - {failing_mm_id} == set(submitted)
        # 1 acquire for mental_models_with_cron() + 1 acquire for this bank (and at most 1 per any unrelated bank in DB)
        # In this isolated xdist group, there should be only our bank -> 2 acquires total, and O(1) queries.
        assert counts.acquires <= 2, f"Expected 1 discovery + 1 bank acquire for D=50, got {counts.acquires}"
        assert counts.queries <= 7, f"Expected O(1) queries for D=50, got {counts.queries}"
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)
