"""What the reflect model reads of a tool result (engine/reflect/presentation.py)."""

from hindsight_api.engine.reflect.presentation import ToolResultPresenter, compact_timestamp


def _observations(*ids: str) -> dict:
    return {
        "query": "q",
        "count": len(ids),
        "observations": [
            {
                "id": i,
                "text": f"fact {i}",
                "fact_type": "observation",
                "mentioned_at": "2026-03-07T12:34:56.789+00:00",
                "occurred_start": "2026-03-01T00:00:00+00:00",
                "occurred_end": "2026-03-01T00:00:00+00:00",
                "source_fact_ids": [f"src-{i}"],
            }
            for i in ids
        ],
    }


def test_dates_keep_their_minute():
    assert compact_timestamp("2026-03-07T12:34:56.789+00:00") == "2026-03-07 12:34"
    assert compact_timestamp("2026-03-07T12:34:56Z") == "2026-03-07 12:34"
    # Another offset is converted too: the prompt names one zone for every time (#6441).
    assert compact_timestamp("2026-03-07T12:34:56+02:00") == "2026-03-07 10:34"
    assert compact_timestamp(None) is None


def test_observation_is_written_short_but_keeps_every_fact():
    item = ToolResultPresenter().present(_observations("uuid-a"))["observations"][0]
    assert item == {
        "id": "o1",
        "text": "fact uuid-a",
        "mentioned_at": "2026-03-07 12:34",
        "occurred_start": "2026-03-01 00:00",
        "source_fact_ids": ["f1"],
    }


def test_a_distinct_occurred_end_and_a_mixed_fact_type_are_kept():
    out = ToolResultPresenter().present(
        {
            "memories": [
                {
                    "id": "m",
                    "text": "t",
                    "fact_type": "experience",
                    "occurred_start": "2026-03-01T00:00:00+00:00",
                    "occurred_end": "2026-03-04T00:00:00+00:00",
                }
            ]
        }
    )
    assert out["memories"][0]["fact_type"] == "experience"
    assert out["memories"][0]["occurred_end"] == "2026-03-04 00:00"


def test_aliases_the_model_writes_back_resolve_to_real_ids():
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a", "uuid-b"))
    args = {"memory_ids": ["o2", "o1", "unknown"], "query": "o1 again", "reason": "o2"}
    assert presenter.resolve(args) == {
        "memory_ids": ["uuid-b", "uuid-a", "unknown"],
        "query": "o1 again",
        "reason": "o2",
    }


def test_aliases_cited_in_the_answer_become_real_ids():
    """The answer and a mental model's content outlive the reflect, its aliases do not (#4876)."""
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a", "uuid-b"))
    args = {
        "answer": "o1 contradicts o2 (see [o2]); c9 and vitamin C1 are untouched",
        "markdown": "## o1\n\no2 supersedes o1.",
    }
    assert presenter.resolve(args) == {
        "answer": "uuid-a contradicts uuid-b (see [uuid-b]); c9 and vitamin C1 are untouched",
        "markdown": "## uuid-a\n\nuuid-b supersedes uuid-a.",
    }
    assert presenter.resolve_text("o10 is not o1") == "o10 is not uuid-a"


def test_an_alias_inside_an_identifier_is_left_alone():
    """Low aliases are handed out in nearly every reflect, so a ``\\b`` match also hit
    identifiers in the facts: ``tra64-v1-c2-ui1`` came back as ``tra64-v1-<chunk id>-ui1``
    and ``admin@f5-1.example.org`` as ``admin@<uuid>-1.example.org`` (#6150)."""
    presenter = ToolResultPresenter()
    presenter.present({"memories": [{"id": f"fact-{n}", "text": "x"} for n in range(1, 6)]})
    presenter.present(_observations("uuid-a"))
    presenter.present({"chunks": {"bank_doc-a_0": {"chunk_text": "a"}, "bank_doc-b_0": {"chunk_text": "b"}}})
    # A range is left as written too: it never named the aliases between its ends.
    for text in (
        "tra64-v1-c2-ui1",
        "runtime tra64-v1-c2",
        "o1-preview",
        "src/c2/x",
        "c2.example",
        "ns:c2",
        "c1-c2",
        "ssh admin@f5-1.example.org",
        "f5@host",
        "user@f5",
    ):
        assert presenter.resolve_text(text) == text
    # The done answer and a refreshed page's markdown go through the same path.
    assert presenter.resolve(
        {"answer": "Candidate tra64-v1-c2-ui1 (runtime tra64-v1-c2), cited [c2]", "markdown": "f5-2.example.org: f5"}
    ) == {
        "answer": "Candidate tra64-v1-c2-ui1 (runtime tra64-v1-c2), cited [bank_doc-b_0]",
        "markdown": "f5-2.example.org: fact-5",
    }


def test_an_alias_followed_by_punctuation_still_resolves():
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a"))
    assert presenter.resolve_text("o1, (o1), [o1], `o1`, o1's, o1: and o1.\n- o1") == (
        "uuid-a, (uuid-a), [uuid-a], `uuid-a`, uuid-a's, uuid-a: and uuid-a.\n- uuid-a"
    )


def test_an_item_already_shown_is_referenced_not_repeated():
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a"))
    again = presenter.present(_observations("uuid-a", "uuid-b"))
    assert [o["id"] for o in again["observations"]] == ["o2"]
    assert again["already_shown"] == {"observations": ["o1"]}


def test_a_search_that_matched_only_seen_items_is_not_shown_as_empty():
    """An empty list beside `already_shown` read as "nothing found".

    A page refresh's repeat search came back as `"observations": []` plus the aliases it
    matched, and the model wrote "the search returned no results" although it had matched
    observations on the topic. With every match already shown, the list is left out.
    """
    presenter = ToolResultPresenter()
    presenter.present(_observations("uuid-a", "uuid-b"))
    again = presenter.present(_observations("uuid-b", "uuid-a"))
    assert "observations" not in again
    assert again["already_shown"] == {"observations": ["o2", "o1"]}


def test_a_search_that_found_nothing_still_says_so():
    assert ToolResultPresenter().present(_observations())["observations"] == []


def test_reading_a_page_seen_as_a_snippet_returns_its_text():
    """The dedupe keys on the shape, not the id alone.

    `search_mental_models` shows the best hits whole and the rest as snippets, so
    the SAME page id legitimately comes back twice: once truncated, once in full
    from the `read_mental_models` the model then issues. Keying on the id alone
    answered that read with `already_shown` and an empty list — the model asked
    for the page and was handed nothing, which the system story
    `test_37_mental_model_reads` caught end to end.
    """
    presenter = ToolResultPresenter()
    presenter.present({"mental_models": [{"id": "uuid-a", "snippet": "Alice lives in", "content_chars": 407}]})

    read = presenter.present({"mental_models": [{"id": "uuid-a", "content": "Alice lives in Berlin."}]})

    assert [p["content"] for p in read["mental_models"]] == ["Alice lives in Berlin."]
    assert "already_shown" not in read
    # A second read of the same page is still a back-reference.
    assert presenter.present({"mental_models": [{"id": "uuid-a", "content": "Alice lives in Berlin."}]}) == {
        "already_shown": {"mental_models": ["p1"]},
    }


def test_chunks_lose_their_long_keys_and_bookkeeping():
    out = ToolResultPresenter().present(
        {
            "memories": [],
            "chunks": {
                "bank_doc-uuid_3": {"chunk_text": "a", "chunk_index": 3, "truncated": False},
                "bank_doc-uuid_4": {"chunk_text": "b", "chunk_index": 4, "truncated": True},
            },
        }
    )
    assert out["chunks"] == {"c1": {"chunk_text": "a"}, "c2": {"chunk_text": "b", "truncated": True}}


def test_error_results_pass_through_untouched():
    error = {"error": "recall requires a query parameter"}
    assert ToolResultPresenter().present(error) is error


def test_drop_unseen_ids_keeps_only_uuids_the_model_read():
    seen = "3f2a9c1e-0b4d-4e6f-8a1b-2c3d4e5f6a7b"
    presenter = ToolResultPresenter()
    presenter.see("asked about 11111111-2222-4333-8444-555555555555")
    presenter.present({"memories": [{"id": seen, "text": "x"}]})

    text = f"{seen.upper()} 11111111-2222-4333-8444-555555555555 3f2a9c1e-0000-4e6f-8a1b-2c3d4e5f6a7b"
    assert presenter.drop_unseen_ids(text) == f"{seen.upper()} 11111111-2222-4333-8444-555555555555 [unverified id]"


def test_expand_names_the_memory_by_the_alias_the_model_used():
    """expand of o1 comes back as o1 with short dates, not under its UUID (#7257)."""
    presenter = ToolResultPresenter()
    presenter.present(_observations("11111111-1111-1111-1111-111111111111"))
    expanded = presenter.present(
        {
            "results": [
                {
                    "memory_id": "11111111-1111-1111-1111-111111111111",
                    "memory": {
                        "id": "11111111-1111-1111-1111-111111111111",
                        "text": "fact",
                        "type": "observation",
                        "mentioned_at": "2026-03-07T12:34:56.789+00:00",
                    },
                },
                {
                    "memory_id": "22222222-2222-2222-2222-222222222222",
                    "memory": {"id": "22222222-2222-2222-2222-222222222222", "text": "raw", "type": "world"},
                    "chunk": {
                        "id": "bank_doc_0",
                        "text": "chunk text",
                        "index": 0,
                        "mentioned_at": "2026-03-07T12:34:56Z",
                    },
                },
                {"memory_id": "nope", "error": "Memory not found: nope"},
                {"memory_id": "11111111-1111-1111-1111-111111111111", "error": "Memory not found"},
            ]
        }
    )
    first, second, missing, missing_known = expanded["results"]
    assert first["memory_id"] == "o1"
    assert first["memory"] == {"id": "o1", "text": "fact", "type": "observation", "mentioned_at": "2026-03-07 12:34"}
    assert second["memory_id"] == "f2" and second["memory"]["id"] == "f2"  # f1 is o1's source fact
    assert second["chunk"]["id"] == "c1" and second["chunk"]["mentioned_at"] == "2026-03-07 12:34"
    assert missing == {"memory_id": "nope", "error": "Memory not found: nope"}
    assert missing_known["memory_id"] == "o1"
    assert presenter.resolve(["o1", "f2", "c1"]) == [
        "11111111-1111-1111-1111-111111111111",
        "22222222-2222-2222-2222-222222222222",
        "bank_doc_0",
    ]


def test_a_text_only_presenter_shows_a_memory_as_its_text_and_dates():
    """The session watcher's reflect reads each memory without its entities, tags and metadata."""
    item = {
        "id": "8b0e2f8e-0a0b-4c4c-9e9e-1a2b3c4d5e6f",
        "text": "Half cents round down.",
        "fact_type": "world",
        "entities": ["rounding", "pay"],
        "tags": ["source:chat"],
        "metadata": {"ref_id": "chat:x"},
        "context": "developer chat",
        "mentioned_at": "2026-12-11T03:50:55.320000+00:00",
        "source_fact_ids": [],
    }
    (shown,) = ToolResultPresenter(text_only=True).present({"memories": [item]})["memories"]
    assert set(shown) == {"id", "text", "fact_type", "mentioned_at", "source_fact_ids"}
    (full,) = ToolResultPresenter().present({"memories": [item]})["memories"]
    assert {"entities", "tags", "metadata", "context"} <= set(full)


def test_chunks_already_shown_are_referenced_not_repeated():
    presenter = ToolResultPresenter()
    first = presenter.present(
        {
            "chunks": {
                "bank_doc_0": {"chunk_text": "first chunk", "chunk_index": 0, "truncated": False},
            }
        }
    )
    assert first["chunks"] == {"c1": {"chunk_text": "first chunk"}}
    assert "already_shown" not in first

    second = presenter.present(
        {
            "chunks": {
                "bank_doc_0": {"chunk_text": "first chunk", "chunk_index": 0, "truncated": False},
                "bank_doc_1": {"chunk_text": "second chunk", "chunk_index": 1, "truncated": False},
            }
        }
    )
    assert second["chunks"] == {"c2": {"chunk_text": "second chunk"}}
    assert second["already_shown"] == {"chunks": ["c1"]}

    all_seen = presenter.present(
        {
            "chunks": {
                "bank_doc_1": {"chunk_text": "second chunk", "truncated": False},
                "bank_doc_0": {"chunk_text": "first chunk", "truncated": False},
            }
        }
    )
    assert "chunks" not in all_seen
    assert all_seen["already_shown"] == {"chunks": ["c2", "c1"]}


def test_empty_chunks_map_is_preserved():
    out = ToolResultPresenter().present({"chunks": {}})
    assert out == {"chunks": {}}


def test_full_chunk_is_shown_after_truncated_copy_but_not_vice_versa():
    presenter = ToolResultPresenter()
    first = presenter.present({"chunks": {"bank_doc_0": {"chunk_text": "short...", "truncated": True}}})
    assert first["chunks"] == {"c1": {"chunk_text": "short...", "truncated": True}}

    # Repeating the same truncated copy is suppressed.
    repeat_trunc = presenter.present({"chunks": {"bank_doc_0": {"chunk_text": "short...", "truncated": True}}})
    assert "chunks" not in repeat_trunc
    assert repeat_trunc["already_shown"] == {"chunks": ["c1"]}

    # An untruncated copy of the same chunk ID is still shown.
    full = presenter.present({"chunks": {"bank_doc_0": {"chunk_text": "full chunk text", "truncated": False}}})
    assert full["chunks"] == {"c1": {"chunk_text": "full chunk text"}}
    assert "already_shown" not in full

    # Once the full chunk has been shown, a later truncated copy is suppressed.
    later_trunc = presenter.present({"chunks": {"bank_doc_0": {"chunk_text": "short...", "truncated": True}}})
    assert "chunks" not in later_trunc
    assert later_trunc["already_shown"] == {"chunks": ["c1"]}


def test_longer_truncated_chunk_is_shown_while_equal_or_shorter_prefix_is_suppressed():
    presenter = ToolResultPresenter()
    first = presenter.present({"chunks": {"bank_doc_0": {"chunk_text": "alpha beta", "truncated": True}}})
    assert first["chunks"] == {"c1": {"chunk_text": "alpha beta", "truncated": True}}
    assert "already_shown" not in first

    # Increasing max_chunk_tokens returns a longer truncated prefix with new text: must be shown.
    longer = presenter.present({"chunks": {"bank_doc_0": {"chunk_text": "alpha beta gamma delta", "truncated": True}}})
    assert longer["chunks"] == {"c1": {"chunk_text": "alpha beta gamma delta", "truncated": True}}
    assert "already_shown" not in longer

    # Repeating the same or a shorter truncated prefix is suppressed.
    same = presenter.present({"chunks": {"bank_doc_0": {"chunk_text": "alpha beta gamma delta", "truncated": True}}})
    assert "chunks" not in same
    assert same["already_shown"] == {"chunks": ["c1"]}

    shorter = presenter.present({"chunks": {"bank_doc_0": {"chunk_text": "alpha beta", "truncated": True}}})
    assert "chunks" not in shorter
    assert shorter["already_shown"] == {"chunks": ["c1"]}

    # Once the full chunk arrives, it is still shown and suppresses all later truncated copies.
    full = presenter.present(
        {"chunks": {"bank_doc_0": {"chunk_text": "alpha beta gamma delta epsilon", "truncated": False}}}
    )
    assert full["chunks"] == {"c1": {"chunk_text": "alpha beta gamma delta epsilon"}}
    assert "already_shown" not in full

    after_full = presenter.present(
        {"chunks": {"bank_doc_0": {"chunk_text": "alpha beta gamma delta eps", "truncated": True}}}
    )
    assert "chunks" not in after_full
    assert after_full["already_shown"] == {"chunks": ["c1"]}


def test_source_facts_are_deduplicated_and_empty_map_is_preserved():
    presenter = ToolResultPresenter()
    assert presenter.present({"source_facts": {}}) == {"source_facts": {}}

    first = presenter.present(
        {
            "source_facts": {
                "fact-1": {"id": "fact-1", "text": "Alice lives in Berlin"},
            }
        }
    )
    assert first["source_facts"] == {"f1": {"id": "f1", "text": "Alice lives in Berlin"}}
    assert "already_shown" not in first

    second = presenter.present(
        {
            "source_facts": {
                "fact-1": {"id": "fact-1", "text": "Alice lives in Berlin"},
                "fact-2": {"id": "fact-2", "text": "Bob works in Munich"},
            }
        }
    )
    assert second["source_facts"] == {"f2": {"id": "f2", "text": "Bob works in Munich"}}
    assert second["already_shown"] == {"source_facts": ["f1"]}

    all_seen = presenter.present(
        {
            "source_facts": {
                "fact-2": {"id": "fact-2", "text": "Bob works in Munich"},
                "fact-1": {"id": "fact-1", "text": "Alice lives in Berlin"},
            }
        }
    )
    assert "source_facts" not in all_seen
    assert all_seen["already_shown"] == {"source_facts": ["f2", "f1"]}


def test_memories_and_source_facts_cross_deduplicate_in_both_directions():
    # Direction 1: memories -> source_facts
    presenter = ToolResultPresenter()
    first = presenter.present({"memories": [{"id": "fact-a", "text": "A"}]})
    assert first["memories"] == [{"id": "f1", "text": "A"}]

    second = presenter.present(
        {
            "source_facts": {
                "fact-a": {"id": "fact-a", "text": "A"},
                "fact-b": {"id": "fact-b", "text": "B"},
            }
        }
    )
    assert second["source_facts"] == {"f2": {"id": "f2", "text": "B"}}
    assert second["already_shown"] == {"source_facts": ["f1"]}

    # Direction 2: source_facts -> memories
    third = presenter.present({"memories": [{"id": "fact-b", "text": "B"}, {"id": "fact-c", "text": "C"}]})
    assert third["memories"] == [{"id": "f3", "text": "C"}]
    assert third["already_shown"] == {"memories": ["f2"]}


def test_non_dict_chunks_and_source_facts_are_handled_safely():
    presenter = ToolResultPresenter()
    first = presenter.present({"chunks": {"c-raw": "plain text"}, "source_facts": {"f-raw": "raw fact"}})
    assert first == {"chunks": {"c1": "plain text"}, "source_facts": {"f1": "raw fact"}}

    second = presenter.present({"chunks": {"c-raw": "plain text"}, "source_facts": {"f-raw": "raw fact"}})
    assert "chunks" not in second
    assert "source_facts" not in second
    assert second["already_shown"] == {"chunks": ["c1"], "source_facts": ["f1"]}
