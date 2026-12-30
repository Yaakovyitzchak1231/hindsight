"""Unit tests for universal near-duplicate filtering in CrossEncoderReranker._rerank."""

from __future__ import annotations

import asyncio

from datetime import datetime, timezone

import numpy as np
import pytest

from hindsight_api.engine.cross_encoder import CrossEncoderModel
from hindsight_api.engine.search.decision_reranker import PROVIDER_NAME as DECISION_MODEL_RERANKER
from hindsight_api.engine.search.reranking import CrossEncoderReranker
from hindsight_api.engine.search.types import MergedCandidate, RetrievalResult


class _FixedScoreCrossEncoder(CrossEncoderModel):
    outputs_probabilities: bool = True

    def __init__(self, scores: list[float], provider: str = "cohere"):
        self._scores = scores
        self._provider = provider

    @property
    def provider_name(self) -> str:
        return self._provider

    async def initialize(self) -> None:
        pass

    async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return list(self._scores)


def _cand(
    unit_id: str,
    text: str,
    fact_type: str = "world",
    *,
    context: str | None = None,
    occurred_start: datetime | None = None,
    occurred_end: datetime | None = None,
) -> MergedCandidate:
    return MergedCandidate(
        retrieval=RetrievalResult(
            id=unit_id,
            text=text,
            fact_type=fact_type,
            context=context,
            occurred_start=occurred_start,
            occurred_end=occurred_end,
        ),
        rrf_score=0.0,
        source_ranks={},
    )


@pytest.mark.asyncio
async def test_embedding_cosine_dedup_drops_lower_ranked_near_duplicate():
    """With stored embeddings, lower-ranked candidates with high cosine similarity are dropped."""
    candidates = [
        _cand("c1", "Alice leads the payments team"),
        _cand("c2", "Alice is the lead of the payments group"),
        _cand("c3", "Bob maintains the search cluster"),
    ]
    # c2 scores higher than c1, so c2 survives and c1 is dropped as a near-duplicate of c2.
    reranker = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.7, 0.9, 0.5]))

    async def _vectors() -> dict[str, np.ndarray]:
        return {
            "c1": np.array([0.99, 0.14]),
            "c2": np.array([1.0, 0.0]),  # cosine(c1, c2) ≈ 0.99 >= 0.97
            "c3": np.array([0.0, 1.0]),  # orthogonal
        }

    res = await reranker.rerank("payments", candidates, dedup=True, embeddings=asyncio.create_task(_vectors()))
    assert [r.id for r in res.results] == ["c2", "c3"]


@pytest.mark.asyncio
async def test_dedup_only_compares_within_matching_fact_type():
    """Candidates with identical embeddings or text but different fact_type are both kept."""
    candidates = [
        _cand("w1", "Marta likes sencha tea", fact_type="world"),
        _cand("o1", "Marta likes sencha tea", fact_type="observation"),
        _cand("e1", "Marta likes sencha tea", fact_type="experience"),
    ]
    reranker = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.9, 0.8, 0.7]))

    async def _vectors() -> dict[str, np.ndarray]:
        v = np.array([1.0, 0.0])
        return {"w1": v, "o1": v, "e1": v}

    res = await reranker.rerank("tea", candidates, dedup=True, embeddings=asyncio.create_task(_vectors()))
    assert [r.id for r in res.results] == ["w1", "o1", "e1"]


@pytest.mark.asyncio
async def test_lexical_jaccard_fallback_when_embeddings_unavailable():
    """When embeddings are None or missing, dedup falls back to standard-library Jaccard token overlap."""
    candidates = [
        _cand("a", "Marta likes sencha green tea in the afternoon!"),
        _cand("b", "marta likes sencha green tea in the afternoon"),  # Jaccard = 1.0 -> drop
        _cand("c", "Marta really likes sencha green tea in the afternoon"),  # Jaccard = 8/9 ≈ 0.889 >= 0.85 -> drop
        _cand("d", "Marta likes espresso coffee in the morning"),  # Jaccard < 0.85 -> keep
    ]
    reranker = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.9, 0.8, 0.7, 0.6]))

    res = await reranker.rerank("tea", candidates, dedup=True, embeddings=None)
    assert [r.id for r in res.results] == ["a", "d"]


@pytest.mark.asyncio
async def test_dedup_preserves_opposing_polarity_with_and_without_embeddings():
    """Opposing claims (likes vs does not / doesn't like) are never collapsed, while true repeats still are."""
    candidates = [
        _cand("pos", "Marta likes sencha green tea"),
        _cand("pos_dup", "marta likes sencha green tea!"),
        _cand("neg", "Marta does not like sencha green tea"),
        _cand("neg_contraction", "Marta doesn't like sencha green tea"),
    ]
    reranker = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.95, 0.9, 0.85, 0.8]))

    # Without embeddings (lexical fallback): pos_dup dropped, opposing polarity preserved.
    lexical_res = await reranker.rerank("tea", candidates, dedup=True, embeddings=None)
    assert [r.id for r in lexical_res.results] == ["pos", "neg", "neg_contraction"]

    # Even with identical embeddings, polarity mismatch keeps opposing claims distinct.
    async def _identical_vectors() -> dict[str, np.ndarray]:
        v = np.array([1.0, 0.0])
        return {"pos": v, "pos_dup": v, "neg": v, "neg_contraction": v}

    embed_res = await reranker.rerank(
        "tea", candidates, dedup=True, embeddings=asyncio.create_task(_identical_vectors())
    )
    # pos_dup collapses into pos; neg_contraction collapses into neg (both negative); pos and neg both survive.
    assert [r.id for r in embed_res.results] == ["pos", "neg"]


@pytest.mark.asyncio
async def test_dedup_preserves_same_text_on_different_dates_and_collapses_same_date():
    """Identical facts on different occasions (occurred_start / occurred_end) survive; same-date repeats drop."""
    mar_3 = datetime(2025, 3, 3, 10, 0, tzinfo=timezone.utc)
    mar_10 = datetime(2025, 3, 10, 10, 0, tzinfo=timezone.utc)
    mar_15 = datetime(2025, 3, 15, 10, 0, tzinfo=timezone.utc)
    candidates = [
        _cand("d1", "Alice went climbing at the north gym", occurred_start=mar_3, occurred_end=mar_3),
        _cand("d1_dup", "Alice went climbing at the north gym", occurred_start=mar_3, occurred_end=mar_3),
        _cand("d2", "Alice went climbing at the north gym", occurred_start=mar_10, occurred_end=mar_10),
        _cand("d3_range", "Alice went climbing at the north gym", occurred_start=mar_10, occurred_end=mar_15),
    ]
    reranker = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.9, 0.85, 0.8, 0.75]))

    async def _identical_vectors() -> dict[str, np.ndarray]:
        v = np.array([1.0, 0.0])
        return {c.retrieval.id: v for c in candidates}

    res = await reranker.rerank(
        "climbing", candidates, dedup=True, embeddings=asyncio.create_task(_identical_vectors())
    )
    assert [r.id for r in res.results] == ["d1", "d2", "d3_range"]


@pytest.mark.asyncio
async def test_dedup_preserves_same_text_in_different_contexts():
    """Identical facts with different non-empty contexts survive; matching-context repeats drop."""
    candidates = [
        _cand("ctx_ide", "Marta prefers dark mode", context="IDE settings"),
        _cand("ctx_ide_dup", "Marta prefers dark mode", context="ide settings"),
        _cand("ctx_phone", "Marta prefers dark mode", context="phone settings"),
    ]
    reranker = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.9, 0.8, 0.7]))

    res = await reranker.rerank("dark mode", candidates, dedup=True, embeddings=None)
    assert [r.id for r in res.results] == ["ctx_ide", "ctx_phone"]


@pytest.mark.asyncio
async def test_fallback_reranker_receives_and_uses_prefetched_embeddings():
    """When the primary decision reranker fails, the prefetched embeddings task stays alive for the fallback."""

    class _FailingDecisionModel(CrossEncoderModel):
        outputs_probabilities: bool = True

        @property
        def provider_name(self) -> str:
            return DECISION_MODEL_RERANKER

        async def initialize(self) -> None:
            pass

        async def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            raise RuntimeError("decision model unavailable")

    candidates = [
        # Paraphrased repeat with low lexical overlap — only embedding cosine dedup catches it.
        _cand("p1", "Alice leads the billing platform"),
        _cand("p2", "Payments infrastructure is run by Alice"),
        _cand("other", "Bob maintains the search cluster"),
    ]
    fallback = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.9, 0.8, 0.5], provider="cohere"))
    primary = CrossEncoderReranker(cross_encoder=_FailingDecisionModel(), fallback=fallback)

    awaited = False

    async def _vectors() -> dict[str, np.ndarray]:
        nonlocal awaited
        await asyncio.sleep(0)
        awaited = True
        return {
            "p1": np.array([1.0, 0.0]),
            "p2": np.array([0.995, 0.099]),  # cosine ≈ 0.995 >= 0.97
            "other": np.array([0.0, 1.0]),
        }

    task = asyncio.create_task(_vectors())
    res = await primary.rerank("billing", candidates, dedup=True, embeddings=task)
    assert awaited is True
    assert not task.cancelled()
    assert res.provider_name == "cohere"
    assert [r.id for r in res.results] == ["p1", "other"]


@pytest.mark.asyncio
async def test_lexical_fallback_when_embedding_fetch_raises():
    """If the prefetched embeddings task fails, reranking degrades to lexical dedup instead of failing."""
    candidates = [
        _cand("a", "Rate limit is 100 requests per minute"),
        _cand("b", "Rate limit is 100 requests per minute."),
        _cand("c", "Auth tokens expire after one hour"),
    ]
    reranker = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.9, 0.8, 0.5]))

    async def _broken_vectors() -> dict[str, np.ndarray]:
        raise RuntimeError("vector store unavailable")

    res = await reranker.rerank("limits", candidates, dedup=True, embeddings=asyncio.create_task(_broken_vectors()))
    assert [r.id for r in res.results] == ["a", "c"]


@pytest.mark.asyncio
async def test_dedup_disabled_keeps_duplicates_and_cancels_unused_embeddings():
    """When dedup=False, duplicates stay and any passed embeddings task is cancelled."""
    candidates = [
        _cand("a", "Marta likes sencha"),
        _cand("b", "Marta likes sencha"),
    ]
    reranker = CrossEncoderReranker(cross_encoder=_FixedScoreCrossEncoder([0.9, 0.8]))

    async def _never_finish() -> dict[str, np.ndarray]:
        await asyncio.sleep(60)
        return {}

    task = asyncio.create_task(_never_finish())
    res = await reranker.rerank("tea", candidates, dedup=False, embeddings=task)
    assert [r.id for r in res.results] == ["a", "b"]
    with pytest.raises(asyncio.CancelledError):
        await task
