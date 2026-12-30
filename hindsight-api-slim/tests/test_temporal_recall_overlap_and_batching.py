"""Regression and parity tests for overlapping temporal recall and batched spreading.

Covers:
1. `PostgresMemories.recall_unified` overlaps `temporal_search` with `search` and `_run_graph`
   when `temporal_window` is set.
2. `PostgresMemories.recall_unified` completes without deadlock under `BudgetedPool(max_connections=1)`
   and skips extra connection acquisition when `temporal_window` is `None`.
3. `retrieve_temporal_combined_sql` batches multi-fact-type BFS spreading into one paired-unnest
   query per hop (`<= 1 + max_iterations` = 6 fetches across 3 fact types) while preserving
   Oracle (`backend_type == "oracle"`) compatibility.
4. Batched multi-fact-type spreading in PostgreSQL produces identical IDs, `temporal_score`, and
   `temporal_proximity` to per-fact-type spreading, including cross-fact-type link isolation,
   duplicate-link deduplication, and budget cutoffs.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import asyncpg
import pytest

from hindsight_api.engine.db_budget import budgeted_operation
from hindsight_api.engine.memories.base import SemanticBm25Result
from hindsight_api.engine.memories.pg.recall import retrieve_temporal_combined_sql
from hindsight_api.engine.memories.postgres import PostgresMemories
from hindsight_api.engine.schema import fq_store_table_explicit as fq_table
from hindsight_api.engine.search import retrieval as retrieval_module
from hindsight_api.engine.search.types import GraphRetrieval, RetrievalResult

EMBED_DIM = 384
_QUERY = "[" + ",".join(["1.0"] + ["0.0"] * (EMBED_DIM - 1)) + "]"
_SIM_100 = _QUERY


@dataclass(slots=True)
class _EntryPointRow:
    """Typed fixture row for temporal entry-point stub responses."""

    id: str
    text: str
    context: str | None
    event_date: datetime
    occurred_start: datetime | None
    occurred_end: datetime | None
    mentioned_at: datetime
    fact_type: str
    proof_count: int
    document_id: str | None
    chunk_id: str | None
    tags: list[str] | None
    metadata: str | None
    similarity: float


@dataclass(slots=True)
class _SpreadingNeighborRow:
    """Typed fixture row for batched temporal spreading stub responses."""

    from_unit_id: str
    id: str
    text: str
    context: str | None
    event_date: datetime
    occurred_start: datetime | None
    occurred_end: datetime | None
    mentioned_at: datetime
    fact_type: str
    document_id: str | None
    chunk_id: str | None
    tags: list[str] | None
    metadata: str | None
    proof_count: int
    weight: float
    link_type: str
    similarity: float


def _result(unit_id: str, fact_type: str) -> RetrievalResult:
    return RetrievalResult(id=unit_id, text=f"{fact_type}-{unit_id}", fact_type=fact_type)


@pytest.mark.asyncio
async def test_recall_unified_overlaps_temporal_with_search_and_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """`temporal_search` runs concurrently with both `search` and `_run_graph`."""
    store = PostgresMemories({})
    fact_types = ["world", "experience", "observation"]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)

    search_started = asyncio.Event()
    temporal_started = asyncio.Event()
    search_conn_released = asyncio.Event()
    graph_started = asyncio.Event()
    allow_temporal_finish = asyncio.Event()

    overlapped_with_search = False
    overlapped_with_graph = False
    search_released_before_graph = False
    active_conns = 0
    peak_conns = 0

    @asynccontextmanager
    async def fake_acquire_with_retry(pool: Any, *args: Any, **kwargs: Any) -> AsyncIterator[object]:
        nonlocal active_conns, peak_conns
        active_conns += 1
        peak_conns = max(peak_conns, active_conns)
        conn_token = object()
        try:
            yield conn_token
        finally:
            active_conns -= 1
            if search_started.is_set() and not graph_started.is_set():
                search_conn_released.set()

    async def fake_search(self: PostgresMemories, **kwargs: Any) -> dict[str, SemanticBm25Result]:
        nonlocal overlapped_with_search
        search_started.set()
        # Wait until temporal_search has also entered while search is still running.
        await asyncio.wait_for(temporal_started.wait(), timeout=2.0)
        overlapped_with_search = True
        return {
            ft: SemanticBm25Result(
                semantic=[_result(f"sem-{ft}", ft)],
                bm25=[_result(f"bm25-{ft}", ft)],
                graph_seeds=[_result(f"seed-{ft}", ft)],
            )
            for ft in kwargs["fact_types"]
        }

    async def fake_temporal_search(self: PostgresMemories, **kwargs: Any) -> dict[str, list[RetrievalResult]]:
        nonlocal overlapped_with_graph
        temporal_started.set()
        await asyncio.wait_for(search_started.wait(), timeout=2.0)
        # Stay in flight until graph retrieval starts to prove overlap with _run_graph too.
        await asyncio.wait_for(graph_started.wait(), timeout=2.0)
        overlapped_with_graph = True
        allow_temporal_finish.set()
        return {ft: [_result(f"temp-{ft}", ft)] for ft in kwargs["fact_types"]}

    class FakeGraphRetriever:
        async def retrieve(self, *, fact_type: str, **kwargs: Any) -> GraphRetrieval:
            nonlocal search_released_before_graph
            search_released_before_graph = search_conn_released.is_set()
            graph_started.set()
            await asyncio.wait_for(allow_temporal_finish.wait(), timeout=2.0)
            return GraphRetrieval([_result(f"graph-{fact_type}", fact_type)], None)

    fake_config = SimpleNamespace(graph_seed_min_similarity=0.3)
    monkeypatch.setattr("hindsight_api.engine.db_utils.acquire_with_retry", fake_acquire_with_retry)
    monkeypatch.setattr(PostgresMemories, "search", fake_search)
    monkeypatch.setattr(PostgresMemories, "temporal_search", fake_temporal_search)
    monkeypatch.setattr(retrieval_module, "_default_graph_retriever", FakeGraphRetriever())
    monkeypatch.setattr("hindsight_api.config.get_config", lambda: fake_config)

    arms = await asyncio.wait_for(
        store.recall_unified(
            conn=object(),
            bank_id="bank-overlap",
            fact_types=fact_types,
            query_embedding=_QUERY,
            query_text="hello",
            limit=10,
            temporal_window=(start, end),
            enable_graph=True,
        ),
        timeout=3.0,
    )

    assert overlapped_with_search is True
    assert overlapped_with_graph is True
    assert search_released_before_graph is True
    assert peak_conns == 2  # search + temporal ran concurrently
    for ft in fact_types:
        assert [r.id for r in arms[ft].semantic] == [f"sem-{ft}"]
        assert [r.id for r in arms[ft].bm25] == [f"bm25-{ft}"]
        assert [r.id for r in arms[ft].graph] == [f"graph-{ft}"]
        assert [r.id for r in arms[ft].temporal] == [f"temp-{ft}"]


@pytest.mark.asyncio
async def test_recall_unified_budget_one_no_deadlock(monkeypatch: pytest.MonkeyPatch) -> None:
    """With `BudgetedPool(max_connections=1)`, concurrent arms serialize cleanly without deadlock."""
    store = PostgresMemories({})
    fact_types = ["world", "experience", "observation"]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)

    class _FakePool:
        def __init__(self) -> None:
            self.active = 0
            self.peak = 0
            self.acquires = 0

        async def acquire(self) -> object:
            self.active += 1
            self.acquires += 1
            self.peak = max(self.peak, self.active)
            return object()

        async def release(self, conn: object) -> None:
            self.active -= 1

    fake_pool = _FakePool()

    async def fake_search(self: PostgresMemories, **kwargs: Any) -> dict[str, SemanticBm25Result]:
        await asyncio.sleep(0.01)
        return {ft: SemanticBm25Result(semantic=[], bm25=[], graph_seeds=[]) for ft in kwargs["fact_types"]}

    async def fake_temporal_search(self: PostgresMemories, **kwargs: Any) -> dict[str, list[RetrievalResult]]:
        await asyncio.sleep(0.01)
        return {ft: [_result(f"t-{ft}", ft)] for ft in kwargs["fact_types"]}

    class FakeGraphRetriever:
        async def retrieve(self, *, pool: Any, fact_type: str, **kwargs: Any) -> GraphRetrieval:
            async with pool.acquire():
                await asyncio.sleep(0.01)
            return GraphRetrieval([_result(f"g-{fact_type}", fact_type)], None)

    fake_config = SimpleNamespace(graph_seed_min_similarity=0.3)
    monkeypatch.setattr(PostgresMemories, "search", fake_search)
    monkeypatch.setattr(PostgresMemories, "temporal_search", fake_temporal_search)
    monkeypatch.setattr(retrieval_module, "_default_graph_retriever", FakeGraphRetriever())
    monkeypatch.setattr("hindsight_api.config.get_config", lambda: fake_config)

    async with budgeted_operation(max_connections=1) as op:
        bpool = op.wrap_pool(fake_pool)
        arms = await asyncio.wait_for(
            store.recall_unified(
                conn=bpool,
                bank_id="bank-budget-1",
                fact_types=fact_types,
                query_embedding=_QUERY,
                query_text="hello",
                limit=10,
                temporal_window=(start, end),
                enable_graph=True,
            ),
            timeout=2.0,
        )

    assert fake_pool.peak == 1
    assert fake_pool.active == 0
    # 1 search + 1 temporal + 3 graph = 5 total serialized acquisitions.
    assert fake_pool.acquires == 5
    for ft in fact_types:
        assert [r.id for r in arms[ft].graph] == [f"g-{ft}"]
        assert [r.id for r in arms[ft].temporal] == [f"t-{ft}"]


@pytest.mark.asyncio
async def test_recall_unified_without_temporal_window_skips_temporal_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-temporal recall skips temporal_search and does not acquire an extra connection."""
    store = PostgresMemories({})
    acquires = 0
    temporal_calls = 0

    @asynccontextmanager
    async def fake_acquire_with_retry(pool: Any, *args: Any, **kwargs: Any) -> AsyncIterator[object]:
        nonlocal acquires
        acquires += 1
        yield object()

    async def fake_search(self: PostgresMemories, **kwargs: Any) -> dict[str, SemanticBm25Result]:
        return {ft: SemanticBm25Result(semantic=[], bm25=[], graph_seeds=None) for ft in kwargs["fact_types"]}

    async def fake_temporal_search(self: PostgresMemories, **kwargs: Any) -> dict[str, list[RetrievalResult]]:
        nonlocal temporal_calls
        temporal_calls += 1
        return {}

    monkeypatch.setattr("hindsight_api.engine.db_utils.acquire_with_retry", fake_acquire_with_retry)
    monkeypatch.setattr(PostgresMemories, "search", fake_search)
    monkeypatch.setattr(PostgresMemories, "temporal_search", fake_temporal_search)

    arms = await store.recall_unified(
        conn=object(),
        bank_id="bank-no-temporal",
        fact_types=["world", "experience", "observation"],
        query_embedding=_QUERY,
        query_text="hello",
        limit=10,
        temporal_window=None,
        enable_graph=False,
    )

    assert acquires == 1
    assert temporal_calls == 0
    assert all(arms[ft].temporal == [] for ft in ["world", "experience", "observation"])


@pytest.mark.asyncio
async def test_recall_unified_temporal_failure_cancels_search_and_releases_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If `temporal_search` fails while `search` is running, `search` is cancelled and connections are released."""
    store = PostgresMemories({})
    fact_types = ["world", "experience"]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)

    search_started = asyncio.Event()
    never_set = asyncio.Event()
    search_cancelled = False
    graph_called = False

    class _FakePool:
        def __init__(self) -> None:
            self.active = 0

        async def acquire(self) -> object:
            self.active += 1
            return object()

        async def release(self, conn: object) -> None:
            self.active -= 1

    fake_pool = _FakePool()

    async def fake_search(self: PostgresMemories, **kwargs: Any) -> dict[str, SemanticBm25Result]:
        nonlocal search_cancelled
        search_started.set()
        try:
            await never_set.wait()
        except asyncio.CancelledError:
            search_cancelled = True
            raise
        return {}

    async def fake_temporal_search(self: PostgresMemories, **kwargs: Any) -> dict[str, list[RetrievalResult]]:
        await asyncio.wait_for(search_started.wait(), timeout=2.0)
        raise RuntimeError("temporal boom")

    class FakeGraphRetriever:
        async def retrieve(self, *, pool: Any, fact_type: str, **kwargs: Any) -> GraphRetrieval:
            nonlocal graph_called
            graph_called = True
            async with pool.acquire():
                return GraphRetrieval([], None)

    fake_config = SimpleNamespace(graph_seed_min_similarity=0.3)
    monkeypatch.setattr(PostgresMemories, "search", fake_search)
    monkeypatch.setattr(PostgresMemories, "temporal_search", fake_temporal_search)
    monkeypatch.setattr(retrieval_module, "_default_graph_retriever", FakeGraphRetriever())
    monkeypatch.setattr("hindsight_api.config.get_config", lambda: fake_config)

    with pytest.raises(RuntimeError, match="temporal boom"):
        async with budgeted_operation(max_connections=4) as op:
            bpool = op.wrap_pool(fake_pool)
            await asyncio.wait_for(
                store.recall_unified(
                    conn=bpool,
                    bank_id="bank-temporal-fail",
                    fact_types=fact_types,
                    query_embedding=_QUERY,
                    query_text="hello",
                    limit=10,
                    temporal_window=(start, end),
                    enable_graph=True,
                ),
                timeout=2.0,
            )

    # Surviving search must already be cancelled and its connection released before recall exits.
    assert search_cancelled is True
    assert graph_called is False
    assert fake_pool.active == 0


@pytest.mark.asyncio
async def test_recall_unified_graph_failure_cancels_temporal_and_sibling_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If one graph arm fails, both `temporal_search` and sibling graph arms are cancelled and awaited."""
    store = PostgresMemories({})
    fact_types = ["world", "experience"]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)

    temporal_started = asyncio.Event()
    sibling_started = asyncio.Event()
    never_set = asyncio.Event()
    temporal_cancelled = False
    sibling_cancelled = False

    class _FakePool:
        def __init__(self) -> None:
            self.active = 0

        async def acquire(self) -> object:
            self.active += 1
            return object()

        async def release(self, conn: object) -> None:
            self.active -= 1

    fake_pool = _FakePool()

    async def fake_search(self: PostgresMemories, **kwargs: Any) -> dict[str, SemanticBm25Result]:
        return {ft: SemanticBm25Result(semantic=[], bm25=[], graph_seeds=[]) for ft in kwargs["fact_types"]}

    async def fake_temporal_search(self: PostgresMemories, **kwargs: Any) -> dict[str, list[RetrievalResult]]:
        nonlocal temporal_cancelled
        temporal_started.set()
        try:
            await never_set.wait()
        except asyncio.CancelledError:
            temporal_cancelled = True
            raise
        return {}

    class FakeGraphRetriever:
        async def retrieve(self, *, pool: Any, fact_type: str, **kwargs: Any) -> GraphRetrieval:
            nonlocal sibling_cancelled
            async with pool.acquire():
                if fact_type == "experience":
                    sibling_started.set()
                    try:
                        await never_set.wait()
                    except asyncio.CancelledError:
                        sibling_cancelled = True
                        raise
                await asyncio.wait_for(temporal_started.wait(), timeout=2.0)
                await asyncio.wait_for(sibling_started.wait(), timeout=2.0)
                raise RuntimeError("graph boom")

    fake_config = SimpleNamespace(graph_seed_min_similarity=0.3)
    monkeypatch.setattr(PostgresMemories, "search", fake_search)
    monkeypatch.setattr(PostgresMemories, "temporal_search", fake_temporal_search)
    monkeypatch.setattr(retrieval_module, "_default_graph_retriever", FakeGraphRetriever())
    monkeypatch.setattr("hindsight_api.config.get_config", lambda: fake_config)

    with pytest.raises(RuntimeError, match="graph boom"):
        async with budgeted_operation(max_connections=4) as op:
            bpool = op.wrap_pool(fake_pool)
            await asyncio.wait_for(
                store.recall_unified(
                    conn=bpool,
                    bank_id="bank-graph-fail",
                    fact_types=fact_types,
                    query_embedding=_QUERY,
                    query_text="hello",
                    limit=10,
                    temporal_window=(start, end),
                    enable_graph=True,
                ),
                timeout=2.0,
            )

    assert temporal_cancelled is True
    assert sibling_cancelled is True
    assert fake_pool.active == 0


@pytest.mark.asyncio
async def test_batched_spreading_caps_fetch_calls_across_three_fact_types() -> None:
    """Spreading across 3 fact types with 6-hop chains issues at most 1 + 5 = 6 `conn.fetch` calls."""
    fact_types = ["world", "experience", "observation"]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)
    in_window = datetime(2025, 1, 15, tzinfo=UTC)
    out_of_window = datetime(2030, 1, 1, tzinfo=UTC)

    # Build a 6-hop chain per fact type: entry (hop 0) -> hop 1 -> ... -> hop 6
    chains: dict[str, list[str]] = {ft: [str(uuid.uuid4()) for _ in range(7)] for ft in fact_types}
    entry_rows: list[_EntryPointRow] = [
        _EntryPointRow(
            id=chains[ft][0],
            text=f"{ft}-entry",
            context=None,
            event_date=in_window,
            occurred_start=None,
            occurred_end=None,
            mentioned_at=in_window,
            fact_type=ft,
            proof_count=1,
            document_id=None,
            chunk_id=None,
            tags=None,
            metadata=None,
            similarity=1.0,
        )
        for ft in fact_types
    ]
    next_hop: dict[tuple[str, str], _SpreadingNeighborRow] = {}
    for ft, ids in chains.items():
        for i in range(6):
            next_hop[(ids[i], ft)] = _SpreadingNeighborRow(
                from_unit_id=ids[i],
                id=ids[i + 1],
                text=f"{ft}-hop-{i + 1}",
                context=None,
                event_date=out_of_window,
                occurred_start=None,
                occurred_end=None,
                mentioned_at=out_of_window,
                fact_type=ft,
                document_id=None,
                chunk_id=None,
                tags=None,
                metadata=None,
                proof_count=1,
                weight=0.9,
                link_type="caused_by",
                similarity=0.95,
            )

    class _StubConn:
        backend_type = "postgresql"

        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple[Any, ...]]] = []

        async def fetch(self, sql: str, *params: Any) -> list[dict[str, Any]]:
            self.calls.append((sql, params))
            if len(self.calls) == 1:
                # Entry point UNION ALL query
                return [asdict(row) for row in entry_rows]
            # Spreading query: params[1] = batch_ids, params[2] = batch_fact_types
            batch_ids = params[1]
            batch_fts = params[2]
            assert isinstance(batch_fts, list), "batch_fact_types must be a list paired with batch_ids"
            assert len(batch_ids) == len(batch_fts)
            rows: list[dict[str, Any]] = []
            for uid, ft in zip(batch_ids, batch_fts):
                neighbor = next_hop.get((uid, ft))
                if neighbor is not None:
                    rows.append(asdict(neighbor))
            return rows

    conn = _StubConn()
    results = await retrieve_temporal_combined_sql(conn, _QUERY, "bank-batch", fact_types, start, end, budget=100)

    # 1 entry-point query + 5 batched spreading hops = 6 total (instead of 1 + 15 = 16).
    assert len(conn.calls) == 6
    for sql, _ in conn.calls[1:]:
        assert "unnest($2::uuid[], $3::text[]) AS src(from_unit_id, src_fact_type)" in sql
        assert "mu.fact_type = src.src_fact_type" in sql

    # Each fact type reached its entry point + 5 hops = 6 results.
    for ft in fact_types:
        assert [r.id for r in results[ft]] == chains[ft][:6]


@pytest.mark.asyncio
async def test_batched_spreading_skips_unnest_on_oracle() -> None:
    """Oracle backends skip unnest spreading and still return entry points for every fact type."""
    fact_types = ["world", "experience"]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)
    in_window = datetime(2025, 1, 15, tzinfo=UTC)
    ids = {ft: str(uuid.uuid4()) for ft in fact_types}
    entry_rows: list[_EntryPointRow] = [
        _EntryPointRow(
            id=ids[ft],
            text=f"{ft}-entry",
            context=None,
            event_date=in_window,
            occurred_start=None,
            occurred_end=None,
            mentioned_at=in_window,
            fact_type=ft,
            proof_count=1,
            document_id=None,
            chunk_id=None,
            tags=None,
            metadata=None,
            similarity=1.0,
        )
        for ft in fact_types
    ]

    class _OracleConn:
        backend_type = "oracle"

        def __init__(self) -> None:
            self.fetch_count = 0

        async def fetch(self, sql: str, *params: Any) -> list[dict[str, Any]]:
            self.fetch_count += 1
            return [asdict(row) for row in entry_rows]

    conn = _OracleConn()
    results = await retrieve_temporal_combined_sql(conn, _QUERY, "bank-oracle", fact_types, start, end, budget=100)

    assert conn.fetch_count == 1
    for ft in fact_types:
        assert [r.id for r in results[ft]] == [ids[ft]]


async def _insert_unit(
    conn: asyncpg.Connection,
    bank_id: str,
    text: str,
    fact_type: str,
    when: datetime,
    embedding: str = _SIM_100,
) -> uuid.UUID:
    row = await conn.fetchrow(
        f"""
        INSERT INTO {fq_table("memory_units")} (bank_id, text, fact_type, embedding, event_date, mentioned_at)
        VALUES ($1, $2, $3, $4::vector, $5, $5)
        RETURNING id
        """,
        bank_id,
        text,
        fact_type,
        embedding,
        when,
    )
    assert row is not None
    return row["id"]


async def _insert_link(
    conn: asyncpg.Connection,
    bank_id: str,
    src: uuid.UUID,
    dst: uuid.UUID,
    link_type: str,
    weight: float,
) -> None:
    await conn.execute(
        f"""
        INSERT INTO {fq_table("memory_links")} (from_unit_id, to_unit_id, link_type, weight, bank_id)
        VALUES ($1, $2, $3, $4, $5)
        """,
        src,
        dst,
        link_type,
        weight,
        bank_id,
    )


class _CountingConn:
    def __init__(self, conn: asyncpg.Connection) -> None:
        self._conn = conn
        self.fetch_count = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def fetch(self, *args: Any, **kwargs: Any) -> list[asyncpg.Record]:
        self.fetch_count += 1
        return await self._conn.fetch(*args, **kwargs)


@pytest.mark.asyncio
async def test_batched_spreading_matches_per_fact_type_in_postgres(pg0_db_url: str) -> None:
    """Multi-fact-type batched spreading matches per-fact-type spreading on real PostgreSQL.

    Exercises:
    - Cross-fact-type link isolation (`mu.fact_type = src.src_fact_type`)
    - Duplicate links to the same target (strongest relation wins)
    - Budget cutoffs dropping the weakest targets per fact type independently
    - Multi-hop chains of different depths across fact types
    - Query count <= 1 + max_iterations (6) across all 3 fact types
    """
    bank_id = f"test_batched_spreading_parity_{uuid.uuid4().hex[:8]}"
    fact_types = ["world", "experience", "observation"]
    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = datetime(2025, 2, 1, tzinfo=UTC)
    mid = datetime(2025, 1, 16, 12, tzinfo=UTC)
    far = datetime(2030, 1, 1, tzinfo=UTC)

    conn = await asyncpg.connect(pg0_db_url)
    try:
        await conn.execute(f"DELETE FROM {fq_table('memory_links')} WHERE bank_id = $1", bank_id)
        await conn.execute(f"DELETE FROM {fq_table('memory_units')} WHERE bank_id = $1", bank_id)

        # World: entry -> strong (duplicate temporal+caused_by), medium, weak + cross-type link to experience
        w_entry = await _insert_unit(conn, bank_id, "world entry", "world", mid)
        w_strong = await _insert_unit(conn, bank_id, "world strong", "world", far)
        w_medium = await _insert_unit(conn, bank_id, "world medium", "world", far)
        w_weak = await _insert_unit(conn, bank_id, "world weak", "world", far)
        w_hop2 = await _insert_unit(conn, bank_id, "world hop2", "world", far + timedelta(days=1))

        await _insert_link(conn, bank_id, w_entry, w_strong, "temporal", 0.9)  # 0.63
        await _insert_link(conn, bank_id, w_entry, w_strong, "caused_by", 0.5)  # 0.70 (wins)
        await _insert_link(conn, bank_id, w_entry, w_medium, "temporal", 0.8)  # 0.56
        await _insert_link(conn, bank_id, w_entry, w_weak, "temporal", 0.2)  # 0.14 (dropped when budget=3)
        await _insert_link(conn, bank_id, w_strong, w_hop2, "caused_by", 0.9)

        # Experience: 4-hop chain + receives a cross-fact-type link from world entry
        e_entry = await _insert_unit(conn, bank_id, "exp entry", "experience", mid)
        e_cross = await _insert_unit(conn, bank_id, "exp cross target", "experience", far)
        e_h1 = await _insert_unit(conn, bank_id, "exp hop1", "experience", far)
        e_h2 = await _insert_unit(conn, bank_id, "exp hop2", "experience", far)
        e_h3 = await _insert_unit(conn, bank_id, "exp hop3", "experience", far)
        e_h4 = await _insert_unit(conn, bank_id, "exp hop4", "experience", far)

        await _insert_link(conn, bank_id, w_entry, e_cross, "caused_by", 1.0)  # must be isolated!
        await _insert_link(conn, bank_id, e_entry, e_h1, "caused_by", 0.9)
        await _insert_link(conn, bank_id, e_h1, e_h2, "caused_by", 0.9)
        await _insert_link(conn, bank_id, e_h2, e_h3, "caused_by", 0.9)
        await _insert_link(conn, bank_id, e_h3, e_h4, "caused_by", 0.9)

        # Observation: entry -> 1 hop only (finishes early while experience continues)
        o_entry = await _insert_unit(conn, bank_id, "obs entry", "observation", mid)
        o_h1 = await _insert_unit(conn, bank_id, "obs hop1", "observation", far)
        await _insert_link(conn, bank_id, o_entry, o_h1, "enables", 0.8)

        # 1. Full budget run: compare batched vs individual per-fact-type runs
        counting = _CountingConn(conn)
        batched_full = await retrieve_temporal_combined_sql(
            counting, _QUERY, bank_id, fact_types, start, end, budget=20
        )
        assert counting.fetch_count <= 6

        for ft in fact_types:
            single = await retrieve_temporal_combined_sql(conn, _QUERY, bank_id, [ft], start, end, budget=20)
            batched_sig = [
                (r.id, round(r.temporal_score or 0.0, 6), round(r.temporal_proximity or 0.0, 6))
                for r in batched_full[ft]
            ]
            single_sig = [
                (r.id, round(r.temporal_score or 0.0, 6), round(r.temporal_proximity or 0.0, 6)) for r in single[ft]
            ]
            assert batched_sig == single_sig, f"Mismatch for fact_type={ft}: {batched_sig} != {single_sig}"

        # Cross-fact-type link target `e_cross` must not appear in world or experience results.
        assert str(e_cross) not in {r.id for r in batched_full["world"]}
        assert str(e_cross) not in {r.id for r in batched_full["experience"]}
        # Duplicate link best-path score on w_strong: 0.5 * 2.0 * 0.7 = 0.70
        w_strong_res = next(r for r in batched_full["world"] if r.id == str(w_strong))
        assert w_strong_res.temporal_score == pytest.approx(0.70)

        # 2. Tight budget=3 run: verify per-fact-type budget cutoff parity
        batched_tight = await retrieve_temporal_combined_sql(conn, _QUERY, bank_id, fact_types, start, end, budget=3)
        for ft in fact_types:
            single_tight = await retrieve_temporal_combined_sql(conn, _QUERY, bank_id, [ft], start, end, budget=3)
            batched_sig = [
                (r.id, round(r.temporal_score or 0.0, 6), round(r.temporal_proximity or 0.0, 6))
                for r in batched_tight[ft]
            ]
            single_sig = [
                (r.id, round(r.temporal_score or 0.0, 6), round(r.temporal_proximity or 0.0, 6))
                for r in single_tight[ft]
            ]
            assert batched_sig == single_sig
        assert str(w_weak) not in {r.id for r in batched_tight["world"]}
        assert {r.id for r in batched_tight["world"]} == {str(w_entry), str(w_strong), str(w_medium)}
    finally:
        await conn.execute(f"DELETE FROM {fq_table('memory_links')} WHERE bank_id = $1", bank_id)
        await conn.execute(f"DELETE FROM {fq_table('memory_units')} WHERE bank_id = $1", bank_id)
        await conn.close()
