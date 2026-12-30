"""Reflect that may answer nothing (``abstain``).

A memory watcher beside a coding agent asks reflect, at every step the agent takes, whether
memory has something the agent must hear. ``abstain`` is only that permission: reflect retrieves
and reasons as it always does, and its answer is empty when the closing ``done`` says nothing was
found. These tests pin the mechanics with a scripted provider; whether the decisions hold up is
the evals' job.
"""

from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.reflect.agent import ReflectNoAnswerError, run_reflect_agent
from hindsight_api.engine.response_models import LLMCallResult, LLMToolCall, LLMToolCallResult, TokenUsage
from tests.reflect_script import closing_echo


class _ScriptedProvider:
    """Answers ``call_with_tools`` from a script; records every call and what the closing call read."""

    def __init__(self, scripted: list[LLMToolCallResult]):
        self._reply = closing_echo(scripted)
        self.tool_choices: list[str] = []
        self.first_user_prompt = ""
        self.plain_calls: list[tuple[str, str]] = []

    async def call_with_tools(self, *, tool_choice, messages, **_):
        self.tool_choices.append(tool_choice.function_name or tool_choice.mode.value)
        self.first_user_prompt = self.first_user_prompt or messages[1]["content"]
        return self._reply(tool_choice=tool_choice)

    async def call(self, *, messages, scope="", **_):
        """The round's query rewrite and any other plain call: echo the prompt."""
        self.plain_calls.append((messages[0]["content"], messages[-1]["content"]))
        return LLMCallResult(content=messages[-1]["content"], usage=TokenUsage(input_tokens=1, output_tokens=1))


def _done(answer: str, found: bool = True) -> LLMToolCallResult:
    return LLMToolCallResult(
        tool_calls=[
            LLMToolCall(id="d", name="done", arguments={"answer": answer, "answer_found": found, "observation_ids": []})
        ],
        finish_reason="tool_calls",
    )


def _observations() -> AsyncMock:
    return AsyncMock(
        return_value={
            "observations": [
                {"id": "obs-rule", "text": "memory suffixes are binary: K=1024"},
                {"id": "obs-ci", "text": "CI runs on GitHub Actions"},
            ]
        }
    )


async def _reflect(provider, *, sufficient=None, prune=None, **kwargs):
    return await run_reflect_agent(
        llm_config=provider,
        bank_id="b",
        query="Does my change go against a recorded decision?",
        bank_profile={"name": "T", "mission": ""},
        search_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        read_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        search_observations_fn=_observations(),
        recall_fn=AsyncMock(return_value={"memories": []}),
        expand_fn=AsyncMock(return_value={"memories": []}),
        has_mental_models=False,
        include_observations=True,
        include_recall=False,
        budget="low",
        max_iterations=4,
        evidence_is_sufficient_fn=sufficient or AsyncMock(return_value=True),
        prune_evidence_fn=prune or AsyncMock(side_effect=lambda q, texts: [1.0 - i / 10 for i in range(len(texts))]),
        abstain=True,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_a_done_reporting_nothing_found_returns_empty_instead_of_text():
    """Abstention is judged at the end: a closing ``done`` that found nothing is silence, not prose."""
    provider = _ScriptedProvider([_done("Nothing conflicts: your change follows the decision.", found=False)])

    result = await _reflect(provider, sufficient=AsyncMock(return_value=True))

    assert result.abstained and result.text == ""


@pytest.mark.asyncio
async def test_not_enough_searches_on_instead_of_abstaining():
    """A first round judged not enough is followed up, as in any reflect: abstaining there missed
    decisions a second search would have found (the session watcher's one-round thoughts)."""
    provider = _ScriptedProvider([_done("Suffixes are binary: K=1024 (decided in #12).")])

    result = await _reflect(provider, sufficient=AsyncMock(return_value=False))

    assert provider.tool_choices, "the loop went on to an LLM turn"
    assert not result.abstained and "K=1024" in result.text


@pytest.mark.asyncio
async def test_an_answer_is_returned_as_any_reflect_answer():
    provider = _ScriptedProvider([_done("Suffixes are binary: K=1024 (decided in #12).")])

    result = await _reflect(provider, sufficient=AsyncMock(return_value=True))

    assert not result.abstained and "K=1024" in result.text


@pytest.mark.asyncio
async def test_an_empty_done_with_abstain_is_silence():
    provider = _ScriptedProvider([_done("")])

    result = await _reflect(provider, sufficient=AsyncMock(return_value=True))

    assert result.abstained and result.text == ""


@pytest.mark.asyncio
async def test_abstain_tells_the_model_it_may_answer_nothing():
    provider = _ScriptedProvider([_done("x")])

    await _reflect(provider, sufficient=AsyncMock(return_value=False))

    assert "answer nothing" in provider.first_user_prompt


@pytest.mark.asyncio
async def test_an_empty_done_without_abstain_still_fails():
    """The pre-existing contract (#2959): an answer that is not there is an error unless asked for."""
    provider = _ScriptedProvider([_done("")])
    with pytest.raises(ReflectNoAnswerError):
        await run_reflect_agent(
            llm_config=provider,
            bank_id="b",
            query="q",
            bank_profile={"name": "T", "mission": ""},
            search_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
            read_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
            search_observations_fn=_observations(),
            recall_fn=AsyncMock(return_value={"memories": []}),
            expand_fn=AsyncMock(return_value={"memories": []}),
            has_mental_models=False,
            include_recall=False,
            budget="low",
            max_iterations=3,
            evidence_is_sufficient_fn=AsyncMock(return_value=True),
        )


@pytest.mark.asyncio
async def test_prior_memory_ids_short_circuits_non_stuck_abstain_before_prune_and_synthesis():
    """A non-stuck abstain=True run whose retrieved observation and memory IDs are all in
    prior_memory_ids abstains immediately without calling prune, sufficiency, or synthesis."""
    provider = _ScriptedProvider([_done("Should never be synthesized.")])
    sufficient = AsyncMock(return_value=True)
    prune = AsyncMock(side_effect=lambda q, texts: [1.0 for _ in texts])
    recall = AsyncMock(return_value={"memories": [{"id": "mem-1", "text": "keep 7 retries", "fact_type": "world"}]})

    result = await run_reflect_agent(
        llm_config=provider,
        bank_id="b",
        query="Does my change go against a recorded decision?",
        bank_profile={"name": "T", "mission": ""},
        search_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        read_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        search_observations_fn=_observations(),
        recall_fn=recall,
        expand_fn=AsyncMock(return_value={"memories": []}),
        has_mental_models=False,
        include_observations=True,
        include_recall=True,
        budget="low",
        max_iterations=4,
        evidence_is_sufficient_fn=sufficient,
        prune_evidence_fn=prune,
        abstain=True,
        prior_memory_ids=["obs-rule", "obs-ci", "mem-1"],
        stuck=False,
    )

    assert result.abstained is True
    assert result.abstain_reason == "same_memories"
    assert result.text == ""
    assert prune.await_count == 0
    assert sufficient.await_count == 0
    assert provider.tool_choices == []
    assert [tc.tool for tc in result.tool_trace] == ["search_observations", "recall"]


@pytest.mark.asyncio
async def test_stuck_run_with_same_prior_memory_ids_proceeds_to_synthesis():
    """A stuck=True run (request trigger or failed tool step) bypasses the early sent_memories
    short-circuit and still synthesizes."""
    provider = _ScriptedProvider([_done("Corp override applies when flag starts with beta-.")])
    sufficient = AsyncMock(return_value=True)
    prune = AsyncMock(side_effect=lambda q, texts: [1.0 for _ in texts])
    recall = AsyncMock(return_value={"memories": [{"id": "mem-1", "text": "keep 7 retries", "fact_type": "world"}]})

    result = await run_reflect_agent(
        llm_config=provider,
        bank_id="b",
        query="Does my change go against a recorded decision?",
        bank_profile={"name": "T", "mission": ""},
        search_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        read_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        search_observations_fn=_observations(),
        recall_fn=recall,
        expand_fn=AsyncMock(return_value={"memories": []}),
        has_mental_models=False,
        include_observations=True,
        include_recall=True,
        budget="low",
        max_iterations=4,
        evidence_is_sufficient_fn=sufficient,
        prune_evidence_fn=prune,
        abstain=True,
        prior_memory_ids=["obs-rule", "obs-ci", "mem-1"],
        stuck=True,
    )

    assert result.abstained is False
    assert result.abstain_reason is None
    assert "Corp override" in result.text
    assert prune.await_count == 1
    assert sufficient.await_count == 1
    assert provider.tool_choices == ["done"]


@pytest.mark.asyncio
async def test_new_memory_id_or_empty_retrieval_does_not_early_abstain():
    """If at least one retrieved ID is unseen, or retrieval is empty, the run does not
    short-circuit as same_memories."""
    provider = _ScriptedProvider([_done("New rule applies.")])
    sufficient = AsyncMock(return_value=True)
    prune = AsyncMock(side_effect=lambda q, texts: [1.0 for _ in texts])

    result = await _reflect(
        provider,
        sufficient=sufficient,
        prune=prune,
        prior_memory_ids=["obs-rule"],  # obs-ci is unseen
        stuck=False,
    )
    assert result.abstained is False
    assert "New rule" in result.text
    assert prune.await_count == 1

    # Empty retrieval with non-empty prior_memory_ids must not falsely trigger same_memories.
    provider_empty = _ScriptedProvider([_done("", found=False)])
    result_empty = await run_reflect_agent(
        llm_config=provider_empty,
        bank_id="b",
        query="q",
        bank_profile={"name": "T", "mission": ""},
        search_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        read_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        search_observations_fn=AsyncMock(return_value={"observations": []}),
        recall_fn=AsyncMock(return_value={"memories": []}),
        expand_fn=AsyncMock(return_value={"memories": []}),
        has_mental_models=False,
        include_observations=True,
        include_recall=True,
        budget="low",
        max_iterations=2,
        evidence_is_sufficient_fn=AsyncMock(return_value=True),
        prune_evidence_fn=AsyncMock(return_value=[]),
        abstain=True,
        prior_memory_ids=["obs-rule"],
        stuck=False,
    )
    assert result_empty.abstain_reason is None


@pytest.mark.asyncio
async def test_round_query_caps_already_told_me_while_preserving_files_and_work() -> None:
    """round_query bounds ALREADY TOLD ME to ALREADY_TOLD_CONTEXT_MAX_CHARS while preserving
    MY LATEST STEP, MY REQUEST, large named files in THE FILE MY REQUEST POINTS TO, and
    WHAT I DID SINCE THE LAST CHECK."""
    from hindsight_api.engine.reflect.prompts import ALREADY_TOLD_CONTEXT_MAX_CHARS, ROUND_SEARCH_QUERY_SYSTEM_PROMPT
    from hindsight_api.engine.sessions import watch as W

    latest_step = 'MY LATEST STEP:\nagent called Edit: {"file_path": "pay/rounding.py"}'
    my_request = "MY REQUEST:\nFix half-cent rounding in pay/rounding.py per /jobs/JOB.md and /jobs/RUNBOOK.md."
    file_one = "/jobs/JOB.md:\n" + ("A" * 7_950) + "\nEND_FILE_ONE"
    file_two = "/jobs/RUNBOOK.md:\n" + ("B" * 7_950) + "\nEND_FILE_TWO"
    request_file = (
        "THE FILE MY REQUEST POINTS TO (its rules are part of my request and are current: where memory "
        f"says otherwise, the file wins and memory is out of date):\n{file_one}{W.REQUEST_FILE_SEP}{file_two}"
    )
    work_section = (
        "WHAT I DID SINCE THE LAST CHECK:\n"
        'agent called Edit: {"file_path": "pay/rounding.py", "new_string": "ROUND_HALF_DOWN"}'
    )
    already_told = "ALREADY TOLD ME:\n" + "\n".join(
        f"Prior #{i:03d}: " + ("long prior thought " * 15) for i in range(80)
    )
    huge_context = "\n\n".join([latest_step, my_request, request_file, work_section, already_told])

    provider = _ScriptedProvider([_done("ok")])
    await _reflect(provider, context=huge_context)

    round_query_prompts = [
        content for system, content in provider.plain_calls if system == ROUND_SEARCH_QUERY_SYSTEM_PROMPT
    ]
    assert len(round_query_prompts) == 1
    sent_context = round_query_prompts[0].split("\n\n## Context\n", 1)[1]
    assert latest_step in sent_context
    assert my_request in sent_context
    assert "END_FILE_ONE" in sent_context
    assert "END_FILE_TWO" in sent_context
    assert work_section in sent_context
    assert "Prior #000:" not in sent_context
    assert "Prior #079:" in sent_context
    trimmed_body = sent_context.split("\n\nALREADY TOLD ME:\n", 1)[1]
    assert len(trimmed_body) <= ALREADY_TOLD_CONTEXT_MAX_CHARS
