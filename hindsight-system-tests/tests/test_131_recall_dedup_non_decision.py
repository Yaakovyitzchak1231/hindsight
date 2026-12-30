"""Recall deduplication on a standard (non-decision) reranker.

``rerank={"dedup": True}`` is no longer restricted to the decision-model reranker.
Through the published client against the default Cohere-compatible reranker:

- True duplicate facts are collapsed so only the top-ranked copy survives.
- Distinct claims — opposing polarity, different dates/occasions, and different
  contexts — are preserved even when their text overlaps heavily or matches verbatim.
"""

from __future__ import annotations

import pytest

from hindsight_system_tests.payloads import consolidation, extracted, fact

pytestmark = pytest.mark.asyncio

TEA_POS = "Marta drinks sencha green tea every morning"
TEA_POS_DUP = "Marta drinks sencha green tea every morning!"
TEA_NEG = "Marta does not drink sencha green tea every morning"

CLIMBING = "Marta went bouldering at the north gym"
DARK_MODE = "Marta prefers dark mode"


def _texts(response) -> list[str]:
    """Each result's fact text without the ' | Involving: ...' suffix."""
    return [result.text.split(" | ")[0] for result in response.results]


async def test_dedup_removes_duplicates_and_preserves_polarity_on_non_decision_reranker(client, llm, bank_id, settled):
    """On a non-decision reranker, dedup=True collapses duplicate repeats while keeping opposing claims."""
    llm.on_step("extract_facts", contains="sencha").returns(
        extracted(
            fact(TEA_POS, who="Marta", entities=["Marta", "sencha"]),
            fact(TEA_POS_DUP, who="Marta", entities=["Marta", "sencha"]),
            fact(TEA_NEG, who="Marta", entities=["Marta", "sencha"]),
        )
    )
    llm.on_step("consolidate").returns(consolidation())

    await client.aretain(bank_id=bank_id, content="Marta and sencha green tea habits.")
    await settled(bank_id)

    without_dedup = await client.arecall(
        bank_id=bank_id,
        query="Does Marta drink sencha green tea every morning?",
        rerank={"dedup": False},
    )
    assert set(_texts(without_dedup)) == {TEA_POS, TEA_POS_DUP, TEA_NEG}
    assert len(without_dedup.results) == 3

    with_dedup = await client.arecall(
        bank_id=bank_id,
        query="Does Marta drink sencha green tea every morning?",
        rerank={"dedup": True},
    )
    surviving = _texts(with_dedup)
    assert len(surviving) == 2
    assert TEA_NEG in surviving
    assert (TEA_POS in surviving) ^ (TEA_POS_DUP in surviving)


async def test_dedup_preserves_distinct_occasions_and_contexts_on_non_decision_reranker(client, llm, bank_id, settled):
    """Identical fact text on different dates or in different contexts survives dedup=True."""
    llm.on_step("extract_facts", contains="March 3").returns(
        extracted(
            fact(
                CLIMBING,
                who="Marta",
                entities=["Marta", "north gym"],
                fact_kind="event",
                occurred_start="2025-03-03T10:00:00Z",
                occurred_end="2025-03-03T12:00:00Z",
            )
        )
    )
    llm.on_step("extract_facts", contains="March 10").returns(
        extracted(
            fact(
                CLIMBING,
                who="Marta",
                entities=["Marta", "north gym"],
                fact_kind="event",
                occurred_start="2025-03-10T10:00:00Z",
                occurred_end="2025-03-10T12:00:00Z",
            )
        )
    )
    llm.on_step("extract_facts", contains="editor setup").returns(
        extracted(fact(DARK_MODE, who="Marta", entities=["Marta"]))
    )
    llm.on_step("extract_facts", contains="mobile phone").returns(
        extracted(fact(DARK_MODE, who="Marta", entities=["Marta"]))
    )
    llm.on_step("consolidate").returns(consolidation())

    await client.aretain(bank_id=bank_id, content="On March 3, Marta went bouldering at the north gym.")
    await client.aretain(bank_id=bank_id, content="On March 10, Marta went bouldering at the north gym.")
    await client.aretain(
        bank_id=bank_id, content="For her editor setup, Marta prefers dark mode.", context="IDE settings"
    )
    await client.aretain(
        bank_id=bank_id, content="On her mobile phone, Marta prefers dark mode.", context="phone settings"
    )
    await settled(bank_id)

    climbing_res = await client.arecall(
        bank_id=bank_id,
        query="When did Marta go bouldering at the north gym?",
        rerank={"dedup": True},
    )
    climbing_dates = {r.occurred_start[:10] for r in climbing_res.results if r.occurred_start}
    assert climbing_dates == {"2025-03-03", "2025-03-10"}

    dark_mode_res = await client.arecall(
        bank_id=bank_id,
        query="Does Marta prefer dark mode?",
        rerank={"dedup": True},
    )
    dark_mode_contexts = {r.context for r in dark_mode_res.results if DARK_MODE in r.text}
    assert dark_mode_contexts == {"IDE settings", "phone settings"}
