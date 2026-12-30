"""Token-budget selection for the facts recall returns.

Recall ranks its candidates and then hands back as many as ``max_tokens`` worth
of fact text. Which facts make it into that answer is what this module decides —
the same job :mod:`hindsight_api.engine.source_facts` does for the provenance
map, and it answers to the same two properties (issues #3221, #3688):

* the budget is spent in **rank order**, so truncation hits the tail of the
  result list and the best-ranked facts are the ones that survive;
* one oversized fact skips itself only — it does not evict every shorter fact
  behind it.

Recall also keeps a floor: as long as the caller asked for a positive budget, a
run that matched something never answers with nothing. When no fact fits at all,
the top-ranked one is returned whole and over budget, because the alternatives
are worse — an empty answer reads as "this bank knows nothing about that", and a
fact clipped mid-sentence would be a claim the memory never made.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


class _FactBudgetPayload(BaseModel):
    """Typed serialization payload for fact token budgeting."""

    text: str
    context: str | None = None
    metadata: dict[str, Any] | None = None
    tags: list[str] | None = None
    entities: list[str] | None = None


def _normalize_metadata(metadata: Mapping[str, Any] | str | None) -> dict[str, Any] | None:
    """Normalize metadata to a non-empty dict, decoding JSONB strings from asyncpg."""
    if not metadata:
        return None
    if isinstance(metadata, str):
        try:
            parsed = json.loads(metadata)
        except (json.JSONDecodeError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) and parsed else None
    return dict(metadata) if metadata else None


def serialize_fact_for_budget(
    text: str,
    *,
    context: str | None = None,
    metadata: Mapping[str, Any] | str | None = None,
    tags: Sequence[str] | None = None,
    entities: Sequence[str] | None = None,
) -> str:
    """Serialize a fact's budget-relevant ``MemoryFact`` payload fields into a string.

    When only ``text`` is populated, returns ``text`` directly so callers with
    plain-text facts pay no serialization overhead. When any of ``context``,
    ``metadata``, ``tags``, or ``entities`` is non-empty, returns a deterministic
    JSON representation containing ``text`` and all populated fields so token
    counting reflects the full serialized payload returned to the caller.
    """
    clean_context = context if context else None
    clean_metadata = _normalize_metadata(metadata)
    clean_tags = list(tags) if tags else None
    clean_entities = list(entities) if entities else None
    if clean_context is None and clean_metadata is None and clean_tags is None and clean_entities is None:
        return text
    payload = _FactBudgetPayload(
        text=text,
        context=clean_context,
        metadata=clean_metadata,
        tags=clean_tags,
        entities=clean_entities,
    )
    return json.dumps(payload.model_dump(exclude_none=True), sort_keys=True, ensure_ascii=False, default=str)


@dataclass(frozen=True)
class FactSelection:
    """The facts that fit the budget, plus what the budget cost."""

    ids: list[str]
    """Selected fact IDs, in rank order."""

    total_tokens: int
    """Tokens the selected facts spend. Exceeds the budget when the floor applied."""

    truncated: bool
    """True when at least one ranked fact was dropped to stay inside the budget.

    Diagnostics only — it feeds the recall log line and trace. It is not worth
    reporting to callers: a broad candidate set usually carries more text than any
    sane budget, so on a bank of any size this is true on nearly every recall.
    """


def select_facts_within_budget(
    *,
    fact_ids_ordered: list[str],
    text_by_id: dict[str, str],
    max_tokens: int,
    count_tokens: Callable[[str], int],
    context_by_id: Mapping[str, str | None] | None = None,
    metadata_by_id: Mapping[str, Mapping[str, Any] | str | None] | None = None,
    tags_by_id: Mapping[str, Sequence[str] | None] | None = None,
    entities_by_id: Mapping[str, Sequence[str] | None] | None = None,
) -> FactSelection:
    """Pick the ranked facts that fit ``max_tokens``.

    ``fact_ids_ordered`` must be in rank order — the budget is spent front to
    back, so their order decides which facts survive when it runs out. IDs absent
    from ``text_by_id`` are skipped without counting as truncation: those rows did
    not resolve at all, which is a different condition from running out of budget.

    When ``context_by_id``, ``metadata_by_id``, ``tags_by_id``, or ``entities_by_id``
    are provided, each candidate's token cost is measured on the serialized payload
    including those fields (via :func:`serialize_fact_for_budget`).

    A non-positive ``max_tokens`` selects nothing and the floor does not apply:
    ``max_tokens=0`` is the documented way to ask for chunks without facts
    (issue #364).
    """
    selected: list[str] = []
    total_tokens = 0
    skipped = False

    def _fact_payload(fact_id: str) -> str | None:
        text = text_by_id.get(fact_id)
        if text is None:
            return None
        return serialize_fact_for_budget(
            text,
            context=context_by_id.get(fact_id) if context_by_id is not None else None,
            metadata=metadata_by_id.get(fact_id) if metadata_by_id is not None else None,
            tags=tags_by_id.get(fact_id) if tags_by_id is not None else None,
            entities=entities_by_id.get(fact_id) if entities_by_id is not None else None,
        )

    for fact_id in fact_ids_ordered:
        payload = _fact_payload(fact_id)
        if payload is None:
            continue
        fact_tokens = count_tokens(payload)
        if total_tokens + fact_tokens > max_tokens:
            skipped = True
            continue
        total_tokens += fact_tokens
        selected.append(fact_id)

    if not selected and skipped and max_tokens > 0:
        # Every candidate is individually over budget. Answering with nothing would be
        # indistinguishable from "no such memory", so spend the floor on the top-ranked
        # fact — the returned `total_tokens` shows the overshoot.
        for fact_id in fact_ids_ordered:
            payload = _fact_payload(fact_id)
            if payload is not None:
                selected.append(fact_id)
                total_tokens = count_tokens(payload)
                break

    return FactSelection(ids=selected, total_tokens=total_tokens, truncated=skipped)
