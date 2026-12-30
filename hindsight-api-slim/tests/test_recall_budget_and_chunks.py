"""Integration tests for recall_async serialized budget accounting, post-Step-6 chunk fetching,
max_tokens=0 chunk-only recall, source_memory_ids writeback, pre-Step-6 entity resolution,
and universal dedup embedding prefetching.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest

from hindsight_api.config import _get_raw_config
from hindsight_api.engine import memory_engine
from hindsight_api.engine.cross_encoder import CrossEncoderModel
from hindsight_api.engine.fact_budget import serialize_fact_for_budget
from hindsight_api.engine.memories.base import ObservationChunkIds, StoredMemory
from hindsight_api.engine.response_models import Budget
from hindsight_api.engine.search.reranking import CrossEncoderReranker
from hindsight_api.engine.search.retrieval import MultiFactTypeRetrievalResult, ParallelRetrievalResult
from hindsight_api.engine.search.types import RetrievalResult
from hindsight_api.models import RequestContext


class _DescendingCrossEncoder(CrossEncoderModel):
    outputs_probabilities: bool = True

    @property
    def provider_name(self) -> str:
        return "cohere"

    async def initialize(self) -> None:
        pass

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        n = len(pairs)
        return [1.0 - (i * 0.1) for i in range(n)]


class _ConfigResolver:
    async def get_bank_config(self, _bank_id: str, _request_context: RequestContext) -> dict[str, object]:
        return {}


class _FakeBackend:
    ops = object()


class _FakeStore:
    def __init__(
        self,
        *,
        chunks_by_id: dict[str, dict[str, Any]] | None = None,
        obs_chunks_by_id: dict[str, list[str]] | None = None,
        obs_sources_by_id: dict[str, list[str]] | None = None,
        source_rows_by_id: dict[str, StoredMemory] | None = None,
        entity_map: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self._chunks_by_id = chunks_by_id or {}
        self._obs_chunks_by_id = obs_chunks_by_id or {}
        self._obs_sources_by_id = obs_sources_by_id or {}
        self._source_rows_by_id = source_rows_by_id or {}
        self._entity_map = entity_map or {}

        self.recall_chunks_calls: list[list[str]] = []
        self.recall_obs_chunk_ids_calls: list[list[uuid.UUID]] = []
        self.recall_obs_sources_calls: list[list[uuid.UUID]] = []
        self.recall_source_facts_calls: list[list[str]] = []
        self.entity_map_calls: list[list[str]] = []

    def store_owned_for(self, _bank_id: str) -> bool:
        return True

    async def full_recall(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def hydrate_results(self, *, bank_id: str, results: list[RetrievalResult]) -> None:
        return None

    async def recall_observation_chunk_ids(
        self,
        *,
        backend: Any,
        ops: Any,
        fq_table: Any,
        bank_id: str,
        observation_ids: list[uuid.UUID],
        carried_sources: dict[str, list[str] | None],
    ) -> ObservationChunkIds:
        self.recall_obs_chunk_ids_calls.append(list(observation_ids))
        chunk_map = {str(oid): list(self._obs_chunks_by_id.get(str(oid), [])) for oid in observation_ids}
        sources_map = {str(oid): list(self._obs_sources_by_id.get(str(oid), [])) for oid in observation_ids}
        return ObservationChunkIds(chunk_ids_by_observation=chunk_map, sources_by_observation=sources_map)

    async def recall_chunks(
        self, *, backend: Any, fq_table: Any, bank_id: str, chunk_ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        self.recall_chunks_calls.append(list(chunk_ids))
        return {cid: self._chunks_by_id[cid] for cid in chunk_ids if cid in self._chunks_by_id}

    async def recall_observation_sources(
        self, *, conn: Any, fq_table: Any, bank_id: str, observation_ids: list[uuid.UUID]
    ) -> dict[str, list[str]]:
        self.recall_obs_sources_calls.append(list(observation_ids))
        return {str(oid): list(self._obs_sources_by_id.get(str(oid), [])) for oid in observation_ids}

    async def recall_source_facts(
        self, *, conn: Any, fq_table: Any, bank_id: str, unit_ids: list[str]
    ) -> dict[str, StoredMemory]:
        self.recall_source_facts_calls.append(list(unit_ids))
        return {uid: self._source_rows_by_id[uid] for uid in unit_ids if uid in self._source_rows_by_id}

    async def entity_map_for_units(
        self, *, conn: Any, fq_table: Any, bank_id: str, unit_ids: list[str]
    ) -> dict[str, list[dict[str, Any]]]:
        self.entity_map_calls.append(list(unit_ids))
        return {uid: list(self._entity_map.get(uid, [])) for uid in unit_ids if uid in self._entity_map}


def _build_engine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    candidates: list[RetrievalResult],
    store: _FakeStore,
    fact_type: str = "world",
) -> memory_engine.MemoryEngine:
    config = _get_raw_config()
    monkeypatch.setattr(config, "recall_strategy_boosts", {})
    monkeypatch.setattr(config, "recency_decay_function", "none")
    monkeypatch.setattr(config, "reranker_max_candidates", 20)
    monkeypatch.setattr(config, "reranker_max_candidates_low", 0)
    monkeypatch.setattr(memory_engine, "get_config", lambda: config)

    engine = memory_engine.MemoryEngine.__new__(memory_engine.MemoryEngine)
    engine._operation_validator = None
    engine._config_resolver = _ConfigResolver()
    engine._search_semaphore = asyncio.Semaphore(2)
    engine._initialized = True
    engine._backend = _FakeBackend()
    engine._read_backend = _FakeBackend()
    engine.embeddings = object()
    engine.query_analyzer = object()
    engine._cross_encoder_reranker = CrossEncoderReranker(cross_encoder=_DescendingCrossEncoder())
    engine._authenticate_tenant = AsyncMock()
    engine._require_bank_exists = AsyncMock()

    async def _embeddings(*_args: object, **_kwargs: object) -> list[list[float]]:
        return [[0.1, 0.2, 0.3]]

    for idx, cand in enumerate(candidates):
        if cand.similarity is None:
            cand.similarity = 1.0 - (idx * 0.05)

    async def _retrieve(*_args: object, **_kwargs: object) -> MultiFactTypeRetrievalResult:
        return MultiFactTypeRetrievalResult(
            results_by_fact_type={
                fact_type: ParallelRetrievalResult(
                    semantic=list(candidates),
                    bm25=[],
                    graph=[],
                    temporal=None,
                    timings={"semantic": 0.0, "bm25": 0.0, "graph": 0.0, "temporal_extraction": 0.0},
                )
            }
        )

    @asynccontextmanager
    async def _fake_acquire(_backend: Any):
        yield object()

    monkeypatch.setattr(memory_engine.embedding_utils, "generate_embeddings_batch", _embeddings)
    monkeypatch.setattr("hindsight_api.engine.search.retrieval.retrieve_all_fact_types_parallel", _retrieve)
    monkeypatch.setattr("hindsight_api.engine.memories.get_memories", lambda: store)
    monkeypatch.setattr(memory_engine, "acquire_with_retry", _fake_acquire)
    return engine


@pytest.mark.asyncio
async def test_chunk_fetch_runs_after_step_6_when_max_tokens_positive(monkeypatch: pytest.MonkeyPatch):
    """When max_tokens > 0, recall_chunks receives only chunk IDs from facts selected by Step 6."""
    f1 = RetrievalResult(
        id=str(uuid.uuid4()),
        text="Alpha fact one",
        fact_type="world",
        chunk_id="chunk-1",
    )
    f2 = RetrievalResult(
        id=str(uuid.uuid4()),
        text="Beta fact two with plenty of extra words to exceed a small token budget",
        fact_type="world",
        chunk_id="chunk-2",
    )
    f3 = RetrievalResult(
        id=str(uuid.uuid4()),
        text="Gamma fact three also with plenty of extra words to exceed the remaining budget",
        fact_type="world",
        chunk_id="chunk-3",
    )
    store = _FakeStore(
        chunks_by_id={
            "chunk-1": {"chunk_text": "Chunk one body", "chunk_index": 0, "document_id": "doc-1"},
            "chunk-2": {"chunk_text": "Chunk two body", "chunk_index": 1, "document_id": "doc-1"},
            "chunk-3": {"chunk_text": "Chunk three body", "chunk_index": 2, "document_id": "doc-1"},
        }
    )
    engine = _build_engine(monkeypatch, candidates=[f1, f2, f3], store=store)

    # Budget fits only f1 (3 tokens), dropping f2 and f3 in Step 6.
    budget = memory_engine.count_tokens(f1.text)
    res = await engine.recall_async(
        bank_id="bank-1",
        query="alpha",
        budget=Budget.LOW,
        fact_type=["world"],
        max_tokens=budget,
        include_chunks=True,
        max_chunk_tokens=1000,
        request_context=RequestContext(),
        _quiet=True,
    )

    assert [f.id for f in res.results] == [f1.id]
    assert store.recall_chunks_calls == [["chunk-1"]]
    assert res.chunks is not None
    assert list(res.chunks.keys()) == ["chunk-1"]


@pytest.mark.asyncio
async def test_max_tokens_zero_still_fetches_chunks_from_pre_trim_candidates(monkeypatch: pytest.MonkeyPatch):
    """max_tokens == 0 returns 0 facts but still fetches chunks from pre-trim candidates (issue #364)."""
    f1 = RetrievalResult(id=str(uuid.uuid4()), text="Fact one", fact_type="world", chunk_id="chunk-1")
    f2 = RetrievalResult(id=str(uuid.uuid4()), text="Fact two", fact_type="world", chunk_id="chunk-2")
    store = _FakeStore(
        chunks_by_id={
            "chunk-1": {"chunk_text": "Chunk one body", "chunk_index": 0, "document_id": "doc-1"},
            "chunk-2": {"chunk_text": "Chunk two body", "chunk_index": 1, "document_id": "doc-1"},
        }
    )
    engine = _build_engine(monkeypatch, candidates=[f1, f2], store=store)

    res = await engine.recall_async(
        bank_id="bank-1",
        query="facts",
        budget=Budget.LOW,
        fact_type=["world"],
        max_tokens=0,
        include_chunks=True,
        max_chunk_tokens=1000,
        request_context=RequestContext(),
        _quiet=True,
    )

    assert res.results == []
    assert store.recall_chunks_calls == [["chunk-1", "chunk-2"]]
    assert res.chunks is not None
    assert list(res.chunks.keys()) == ["chunk-1", "chunk-2"]


@pytest.mark.asyncio
async def test_observation_chunk_fetch_after_step_6_preserves_source_writeback_and_source_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    """Observation chunk lookup runs only for surviving observations, writes back source_memory_ids
    so source-fact enrichment skips recall_observation_sources, and counts full serialized source payloads."""
    obs1_id = str(uuid.uuid4())
    obs2_id = str(uuid.uuid4())
    src1_id = str(uuid.uuid4())
    src2_id = str(uuid.uuid4())

    obs1 = RetrievalResult(id=obs1_id, text="Short obs", fact_type="observation")
    obs2 = RetrievalResult(
        id=obs2_id,
        text="Much longer observation text that will be trimmed out by the tight max_tokens limit",
        fact_type="observation",
    )

    src1 = StoredMemory(
        unit_id=src1_id,
        text="short",
        fact_type="world",
        context="very verbose source context with many extra tokens for budget testing",
        metadata={"origin": "transcript", "section": "appendix"},
        tags=["scope:internal", "team:platform"],
    )
    src2 = StoredMemory(
        unit_id=src2_id,
        text="short",
        fact_type="world",
        context=None,
        metadata=None,
        tags=None,
    )

    store = _FakeStore(
        chunks_by_id={
            "obs1-chunk": {"chunk_text": "Obs 1 source chunk", "chunk_index": 0, "document_id": "doc-1"},
            "obs2-chunk": {"chunk_text": "Obs 2 source chunk", "chunk_index": 1, "document_id": "doc-2"},
        },
        obs_chunks_by_id={
            obs1_id: ["obs1-chunk"],
            obs2_id: ["obs2-chunk"],
        },
        obs_sources_by_id={
            obs1_id: [src1_id, src2_id],
            obs2_id: [src2_id],
        },
        source_rows_by_id={src1_id: src1, src2_id: src2},
    )
    engine = _build_engine(monkeypatch, candidates=[obs1, obs2], store=store, fact_type="observation")

    obs1_budget = memory_engine.count_tokens(obs1.text)
    src2_only_budget = memory_engine.count_tokens(src2.text)

    res = await engine.recall_async(
        bank_id="bank-1",
        query="obs",
        budget=Budget.LOW,
        fact_type=["observation"],
        max_tokens=obs1_budget,
        include_chunks=True,
        max_chunk_tokens=1000,
        include_source_facts=True,
        max_source_facts_tokens=src2_only_budget,
        request_context=RequestContext(),
        _quiet=True,
    )

    # Only obs1 survived Step 6 -> only obs1's chunks were requested.
    assert [f.id for f in res.results] == [obs1_id]
    assert store.recall_obs_chunk_ids_calls == [[uuid.UUID(obs1_id)]]
    assert store.recall_chunks_calls == [["obs1-chunk"]]
    # source_memory_ids writeback prevented a second observation-sources read.
    assert store.recall_obs_sources_calls == []
    # src1 had heavy context/metadata/tags exceeding src2_only_budget, so only src2 fit.
    assert res.source_facts is not None
    assert list(res.source_facts.keys()) == [src2_id]
    assert res.source_facts_truncated is True


@pytest.mark.asyncio
async def test_include_entities_resolves_before_step_6_and_counts_entity_tokens(monkeypatch: pytest.MonkeyPatch):
    """When include_entities=True, entity names are resolved before Step 6 and counted against max_tokens."""
    f1_id = str(uuid.uuid4())
    f2_id = str(uuid.uuid4())
    f1 = RetrievalResult(id=f1_id, text="ok", fact_type="world")
    f2 = RetrievalResult(id=f2_id, text="ok", fact_type="world")

    store = _FakeStore(
        entity_map={
            f1_id: [
                {"entity_id": "e1", "canonical_name": "International Quantum Computing Consortium"},
                {"entity_id": "e2", "canonical_name": "Massachusetts Institute of Technology"},
            ],
            f2_id: [],
        }
    )
    engine = _build_engine(monkeypatch, candidates=[f1, f2], store=store)

    f1_full_tokens = memory_engine.count_tokens(
        serialize_fact_for_budget(
            f1.text,
            entities=["International Quantum Computing Consortium", "Massachusetts Institute of Technology"],
        )
    )
    f2_tokens = memory_engine.count_tokens(f2.text)
    assert f1_full_tokens > f2_tokens

    # Budget fits f2 (plain text) but NOT f1 with its resolved entities.
    res = await engine.recall_async(
        bank_id="bank-1",
        query="ok",
        budget=Budget.LOW,
        fact_type=["world"],
        max_tokens=f2_tokens,
        include_entities=True,
        request_context=RequestContext(),
        _quiet=True,
    )

    assert store.entity_map_calls == [[f1_id, f2_id]]
    assert [f.id for f in res.results] == [f2_id]
    assert res.entities == {}


@pytest.mark.asyncio
async def test_dedup_prefetches_embeddings_for_non_decision_reranker(monkeypatch: pytest.MonkeyPatch):
    """recall_async prefetches _candidate_embeddings and deduplicates when dedup=True on non-decision rerankers."""
    f1_id = str(uuid.uuid4())
    f2_id = str(uuid.uuid4())
    f3_id = str(uuid.uuid4())
    f1 = RetrievalResult(id=f1_id, text="Marta likes sencha tea", fact_type="world")
    f2 = RetrievalResult(id=f2_id, text="Marta enjoys sencha green tea", fact_type="world")
    f3 = RetrievalResult(id=f3_id, text="Leo runs marathons", fact_type="world")

    store = _FakeStore()
    engine = _build_engine(monkeypatch, candidates=[f1, f2, f3], store=store)

    prefetch_calls: list[list[str]] = []

    async def _fake_candidate_embeddings(bank_id: str, unit_ids: list[str]) -> dict[str, np.ndarray]:
        prefetch_calls.append(list(unit_ids))
        return {
            f1_id: np.array([1.0, 0.0]),
            f2_id: np.array([0.99, 0.1]),  # cosine > 0.92 with f1 -> duplicate
            f3_id: np.array([0.0, 1.0]),
        }

    monkeypatch.setattr(engine, "_candidate_embeddings", _fake_candidate_embeddings)

    res = await engine.recall_async(
        bank_id="bank-1",
        query="tea",
        budget=Budget.LOW,
        fact_type=["world"],
        max_tokens=4096,
        dedup=True,
        request_context=RequestContext(),
        _quiet=True,
    )

    assert len(prefetch_calls) == 1
    assert set(prefetch_calls[0]) == {f1_id, f2_id, f3_id}
    assert [f.id for f in res.results] == [f1_id, f3_id]
