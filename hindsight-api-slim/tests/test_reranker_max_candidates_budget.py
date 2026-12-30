"""Unit tests for the per-budget reranker candidate cap (issue #3107).

The cross-encoder always pre-filtered to a flat 300 candidates regardless of the recall budget.
`_resolve_reranker_max_candidates` lets an operator scale that cap by the budget level via env config,
while defaulting (per-level = 0) to the flat `reranker_max_candidates` for full backwards compatibility.
Pure function — no DB, no LLM.
"""

from types import SimpleNamespace

import pytest

from hindsight_api.engine.memory_engine import _resolve_reranker_max_candidates
from hindsight_api.engine.response_models import Budget


def _config(low: int = 0, mid: int = 0, high: int = 0, flat: int = 300) -> SimpleNamespace:
    return SimpleNamespace(
        reranker_max_candidates=flat,
        reranker_max_candidates_low=low,
        reranker_max_candidates_mid=mid,
        reranker_max_candidates_high=high,
    )


def test_all_levels_unset_falls_back_to_flat_default():
    cfg = _config(flat=300)
    for budget in (Budget.LOW, Budget.MID, Budget.HIGH, None):
        assert _resolve_reranker_max_candidates(cfg, budget) == 300


def test_per_level_override_applied_when_set():
    cfg = _config(low=50, mid=200, high=1000, flat=300)
    assert _resolve_reranker_max_candidates(cfg, Budget.LOW) == 50
    assert _resolve_reranker_max_candidates(cfg, Budget.MID) == 200
    assert _resolve_reranker_max_candidates(cfg, Budget.HIGH) == 1000


def test_partial_mapping_falls_back_per_level():
    """An unset level (0) uses the flat default even when other levels are set."""
    cfg = _config(low=50, mid=0, high=1000, flat=300)
    assert _resolve_reranker_max_candidates(cfg, Budget.LOW) == 50
    assert _resolve_reranker_max_candidates(cfg, Budget.MID) == 300  # unset → flat
    assert _resolve_reranker_max_candidates(cfg, Budget.HIGH) == 1000


def test_none_budget_uses_mid_level():
    cfg = _config(low=50, mid=200, high=1000, flat=300)
    assert _resolve_reranker_max_candidates(cfg, None) == 200


def test_default_config_caps_low_budget_at_100_and_keeps_mid_high_at_300(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEFAULT_RERANKER_MAX_CANDIDATES_LOW defaults to 100 while MID/HIGH stay at 300."""
    from hindsight_api.config import (
        DEFAULT_RERANKER_MAX_CANDIDATES,
        DEFAULT_RERANKER_MAX_CANDIDATES_LOW,
        ENV_RERANKER_MAX_CANDIDATES,
        ENV_RERANKER_MAX_CANDIDATES_HIGH,
        ENV_RERANKER_MAX_CANDIDATES_LOW,
        ENV_RERANKER_MAX_CANDIDATES_MID,
        HindsightConfig,
    )

    for var in (
        ENV_RERANKER_MAX_CANDIDATES,
        ENV_RERANKER_MAX_CANDIDATES_LOW,
        ENV_RERANKER_MAX_CANDIDATES_MID,
        ENV_RERANKER_MAX_CANDIDATES_HIGH,
    ):
        monkeypatch.delenv(var, raising=False)

    assert DEFAULT_RERANKER_MAX_CANDIDATES == 300
    assert DEFAULT_RERANKER_MAX_CANDIDATES_LOW == 100

    cfg = HindsightConfig.from_env()
    assert _resolve_reranker_max_candidates(cfg, Budget.LOW) == 100
    assert _resolve_reranker_max_candidates(cfg, Budget.MID) == 300
    assert _resolve_reranker_max_candidates(cfg, Budget.HIGH) == 300
    assert _resolve_reranker_max_candidates(cfg, None) == 300


def test_env_override_for_reranker_max_candidates_low(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting HINDSIGHT_API_RERANKER_MAX_CANDIDATES_LOW overrides the 100 default, and 0 reverts to flat 300."""
    from hindsight_api.config import (
        ENV_RERANKER_MAX_CANDIDATES,
        ENV_RERANKER_MAX_CANDIDATES_HIGH,
        ENV_RERANKER_MAX_CANDIDATES_LOW,
        ENV_RERANKER_MAX_CANDIDATES_MID,
        HindsightConfig,
    )

    for var in (
        ENV_RERANKER_MAX_CANDIDATES,
        ENV_RERANKER_MAX_CANDIDATES_MID,
        ENV_RERANKER_MAX_CANDIDATES_HIGH,
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv(ENV_RERANKER_MAX_CANDIDATES_LOW, "50")
    cfg_custom = HindsightConfig.from_env()
    assert _resolve_reranker_max_candidates(cfg_custom, Budget.LOW) == 50
    assert _resolve_reranker_max_candidates(cfg_custom, Budget.MID) == 300
    assert _resolve_reranker_max_candidates(cfg_custom, Budget.HIGH) == 300

    # 0 = unset → falls back to flat reranker_max_candidates (300)
    monkeypatch.setenv(ENV_RERANKER_MAX_CANDIDATES_LOW, "0")
    cfg_reverted = HindsightConfig.from_env()
    assert _resolve_reranker_max_candidates(cfg_reverted, Budget.LOW) == 300
