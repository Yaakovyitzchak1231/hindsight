"""Tests for the recall max_tokens selection (issue #3688).

The budget must be spent in rank order, an oversized fact must skip only itself,
a run that matched something must never answer with nothing, and any budget skip
must be reported so a caller can tell a truncated answer from an empty bank.
"""

from hindsight_api.engine.fact_budget import select_facts_within_budget, serialize_fact_for_budget


def _count_words(text: str) -> int:
    """Stand-in tokenizer: one token per word, so budgets read literally."""
    return len(text.split())


def _select(texts: dict[str, str], max_tokens: int):
    return select_facts_within_budget(
        fact_ids_ordered=list(texts),
        text_by_id=texts,
        max_tokens=max_tokens,
        count_tokens=_count_words,
    )


class TestBudgetPacking:
    def test_budget_is_spent_in_rank_order(self):
        """The top-ranked facts survive; the tail is what the budget drops."""
        selection = _select({"rank-1": "one two", "rank-2": "three four", "rank-3": "five six"}, max_tokens=4)

        assert selection.ids == ["rank-1", "rank-2"]
        assert selection.total_tokens == 4
        assert selection.truncated is True

    def test_generous_budget_keeps_everything(self):
        selection = _select({"f1": "a b c", "f2": "d e f"}, max_tokens=100)

        assert selection.ids == ["f1", "f2"]
        assert selection.total_tokens == 6
        assert selection.truncated is False

    def test_oversized_fact_does_not_evict_the_facts_behind_it(self):
        """The regression from #3221, on the fact budget this time: one long fact
        used to `break` the loop and drop every shorter fact ranked below it."""
        texts = {"long": "a b c d e f g h", "short-1": "i j", "short-2": "k l"}

        selection = _select(texts, max_tokens=5)

        assert selection.ids == ["short-1", "short-2"]
        assert selection.total_tokens == 4
        assert selection.truncated is True

    def test_unresolvable_ids_are_skipped_without_flagging_truncation(self):
        """A missing text is a missing row, not a budget skip."""
        selection = select_facts_within_budget(
            fact_ids_ordered=["present", "absent"],
            text_by_id={"present": "a b"},
            max_tokens=100,
            count_tokens=_count_words,
        )

        assert selection.ids == ["present"]
        assert selection.truncated is False

    def test_no_candidates_is_not_truncation(self):
        selection = _select({}, max_tokens=100)

        assert selection.ids == []
        assert selection.total_tokens == 0
        assert selection.truncated is False


class TestFloor:
    def test_a_match_is_never_answered_with_nothing(self):
        """#3688: with every fact individually over budget, recall returned [],
        which reads to an agent as 'this bank knows nothing about that'."""
        texts = {"rank-1": "a b c d e", "rank-2": "f g h i j"}

        selection = _select(texts, max_tokens=2)

        assert selection.ids == ["rank-1"]
        assert selection.truncated is True

    def test_the_floor_reports_the_tokens_it_actually_spent(self):
        """The overshoot is visible rather than silently reported as in-budget."""
        selection = _select({"rank-1": "a b c d e"}, max_tokens=2)

        assert selection.total_tokens == 5

    def test_the_floor_takes_the_top_ranked_resolvable_fact(self):
        selection = select_facts_within_budget(
            fact_ids_ordered=["absent", "rank-1", "rank-2"],
            text_by_id={"rank-1": "a b c", "rank-2": "d e f"},
            max_tokens=1,
            count_tokens=_count_words,
        )

        assert selection.ids == ["rank-1"]

    def test_zero_budget_still_means_no_facts(self):
        """max_tokens=0 is the documented way to ask for chunks only (issue #364),
        so the floor must not smuggle a fact into that answer."""
        selection = _select({"rank-1": "a b c"}, max_tokens=0)

        assert selection.ids == []
        assert selection.total_tokens == 0
        assert selection.truncated is True

    def test_negative_budget_selects_nothing(self):
        selection = _select({"rank-1": "a b c"}, max_tokens=-1)

        assert selection.ids == []


class TestSerializedPayloadAccounting:
    def test_counts_context_metadata_tags_and_entities(self):
        """Budget accounting includes context, metadata, tags, and resolved entities."""
        texts = {"rank-1": "hi", "rank-2": "hi"}
        contexts = {"rank-1": "long conversation context with extra words", "rank-2": None}
        metadata = {"rank-1": {"source": "slack", "channel": "eng"}, "rank-2": None}
        tags = {"rank-1": ["team:core", "priority:high"], "rank-2": None}
        entities = {"rank-1": ["Alice", "Bob"], "rank-2": None}

        full_tokens = _count_words(
            serialize_fact_for_budget(
                texts["rank-1"],
                context=contexts["rank-1"],
                metadata=metadata["rank-1"],
                tags=tags["rank-1"],
                entities=entities["rank-1"],
            )
        )
        assert full_tokens > _count_words(texts["rank-1"])

        # Budget=2 fits both by text alone, but rank-1's full serialized payload exceeds it.
        selection = select_facts_within_budget(
            fact_ids_ordered=["rank-1", "rank-2"],
            text_by_id=texts,
            max_tokens=2,
            count_tokens=_count_words,
            context_by_id=contexts,
            metadata_by_id=metadata,
            tags_by_id=tags,
            entities_by_id=entities,
        )

        assert selection.ids == ["rank-2"]
        assert selection.total_tokens == 1
        assert selection.total_tokens <= 2
        assert selection.truncated is True

    def test_single_fact_floor_reports_full_serialized_tokens(self):
        """When every fact's serialized payload exceeds max_tokens, the floor keeps rank-1 and reports its full cost."""
        texts = {"rank-1": "hi", "rank-2": "there"}
        entities = {"rank-1": ["Alice", "Bob", "Charlie"], "rank-2": ["Dave", "Eve", "Frank"]}

        expected_tokens = _count_words(serialize_fact_for_budget(texts["rank-1"], entities=entities["rank-1"]))
        selection = select_facts_within_budget(
            fact_ids_ordered=["rank-1", "rank-2"],
            text_by_id=texts,
            max_tokens=2,
            count_tokens=_count_words,
            entities_by_id=entities,
        )

        assert selection.ids == ["rank-1"]
        assert selection.total_tokens == expected_tokens
        assert selection.total_tokens > 2
        assert selection.truncated is True

    def test_plain_text_fact_without_extra_fields_is_not_inflated(self):
        """Empty/None context, metadata, tags, and entities do not add JSON overhead."""
        assert (
            serialize_fact_for_budget("hello world", context=None, metadata={}, tags=[], entities=[]) == "hello world"
        )
        assert serialize_fact_for_budget("hello world", metadata="{}") == "hello world"

    def test_json_string_metadata_from_db_row_is_decoded_and_counted(self):
        """JSONB metadata strings returned by asyncpg are decoded cleanly without raising."""
        from_str = serialize_fact_for_budget("hello", metadata='{"source": "slack"}')
        from_dict = serialize_fact_for_budget("hello", metadata={"source": "slack"})
        assert from_str == from_dict
        assert '"source": "slack"' in from_str
