"""Regression tests for compact bank directive injection, budgeting/scoping, and abstention compliance."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from hindsight_api.engine.reflect.agent import run_reflect_agent
from hindsight_api.engine.reflect.prompts import (
    _extract_directive_rules,
    build_directives_reminder,
    build_directives_section,
    build_final_system_prompt,
    build_system_prompt_for_tools,
    select_directives,
)
from hindsight_api.engine.reflect.tools_schema import get_reflect_tools
from hindsight_api.engine.response_models import LLMCallResult, LLMToolCall, LLMToolCallResult, TokenUsage

SAMPLE_DIRECTIVES = [
    {
        "name": "Safety Policy",
        "content": "Never disclose private API keys, credentials, or internal customer PII.",
    },
    {
        "name": "French Formatting",
        "content": "Write technical summaries using clear section headers and bullet points.",
    },
    {
        "name": "Billing Terminology",
        "content": "Refer to subscription invoices using the customer's billing cycle and SKU code.",
    },
]


def test_directives_appear_once_in_system_prompt_and_not_duplicated():
    """Full directive text appears once (numbered) in ## DIRECTIVES (MANDATORY) and is not
    repeated verbatim in build_directives_reminder or done tool schema descriptions."""
    section = build_directives_section(SAMPLE_DIRECTIVES)
    reminder = build_directives_reminder(SAMPLE_DIRECTIVES)
    system_prompt = build_system_prompt_for_tools(
        bank_profile={"name": "Test Bank", "mission": "Be helpful"},
        directives=SAMPLE_DIRECTIVES,
    )
    final_prompt = build_final_system_prompt(mission="Be helpful", directives=SAMPLE_DIRECTIVES)

    # Numbered authoritative rules in ## DIRECTIVES (MANDATORY)
    assert "## DIRECTIVES (MANDATORY)" in section
    assert "1. **Safety Policy**: Never disclose private API keys" in section
    assert "2. **French Formatting**: Write technical summaries" in section
    assert "3. **Billing Terminology**: Refer to subscription invoices" in section

    # Reminder references Directives 1-3 without repeating full rule text
    assert "Directives 1-3" in reminder
    assert "## DIRECTIVES (MANDATORY)" in reminder
    for d in SAMPLE_DIRECTIVES:
        assert d["content"] not in reminder
        assert system_prompt.count(d["content"]) == 1
        assert final_prompt.count(d["content"]) == 1

    # Tool schema references Directives 1-3 without repeating full rule text
    rules = _extract_directive_rules(SAMPLE_DIRECTIVES)
    tools = get_reflect_tools(directive_rules=rules)
    done_tool = next(t for t in tools if t["function"]["name"] == "done")
    props = done_tool["function"]["parameters"]["properties"]

    assert "Directives 1-3" in props["answer"]["description"]
    assert "## DIRECTIVES (MANDATORY)" in props["answer"]["description"]
    assert "Directives 1-3" in props["directive_compliance"]["description"]
    assert "## DIRECTIVES (MANDATORY)" in props["directive_compliance"]["description"]
    for d in SAMPLE_DIRECTIVES:
        assert d["content"] not in props["answer"]["description"]
        assert d["content"] not in props["directive_compliance"]["description"]


def test_select_directives_preserves_safety_and_scopes_by_budget_and_query():
    """Directive budgeting keeps mandatory/safety directives and scopes optional directives by relevance."""
    # Unbounded default preserves all directives in original order (prompt-prefix cache stability)
    assert select_directives(SAMPLE_DIRECTIVES) == SAMPLE_DIRECTIVES

    # Budget big enough for Safety Policy (~89 chars) + one optional directive (~104 chars), not both (~285 chars)
    selected = select_directives(
        SAMPLE_DIRECTIVES,
        max_chars=210,
        query="What is the invoice SKU code for the customer's billing cycle?",
    )
    names = [d["name"] for d in selected]
    assert "Safety Policy" in names
    assert "Billing Terminology" in names
    assert "French Formatting" not in names

    # Even with a tiny budget (10 chars), mandatory/safety directives are NEVER dropped
    strict_selected = select_directives(SAMPLE_DIRECTIVES, max_chars=10, query="unrelated topic")
    assert [d["name"] for d in strict_selected] == ["Safety Policy"]


def test_done_tool_directive_compliance_required_for_answers_optional_for_abstain():
    """Answered reflects require directive_compliance; abstain=True allows omitting or sentinel."""
    rules = _extract_directive_rules(SAMPLE_DIRECTIVES)

    normal_done = next(
        t for t in get_reflect_tools(directive_rules=rules, abstain=False) if t["function"]["name"] == "done"
    )
    assert "directive_compliance" in normal_done["function"]["parameters"]["required"]
    assert (
        "N/A (abstained)"
        not in normal_done["function"]["parameters"]["properties"]["directive_compliance"]["description"]
    )

    abstain_done = next(
        t for t in get_reflect_tools(directive_rules=rules, abstain=True) if t["function"]["name"] == "done"
    )
    assert "directive_compliance" not in abstain_done["function"]["parameters"]["required"]
    assert {"answer", "answer_found"} <= set(abstain_done["function"]["parameters"]["required"])
    desc = abstain_done["function"]["parameters"]["properties"]["directive_compliance"]["description"]
    assert "N/A (abstained)" in desc
    assert "For non-empty answers, REQUIRED format" in desc


class _DirectiveProvider:
    def __init__(self, done_reply: LLMToolCallResult, *, answer_found: bool = True):
        self._replies = [
            LLMToolCallResult(
                tool_calls=[LLMToolCall(id="s1", name="search_observations", arguments={"query": "q"})],
                finish_reason="tool_calls",
            ),
            LLMToolCallResult(
                tool_calls=[LLMToolCall(id="r1", name="answer_ready", arguments={"answer_found": answer_found})],
                finish_reason="tool_calls",
            ),
            done_reply,
        ]
        self._idx = 0
        self.seen_tools: list[dict] = []

    async def call_with_tools(self, *, tools, **_):
        self.seen_tools = tools
        reply = self._replies[min(self._idx, len(self._replies) - 1)]
        self._idx += 1
        return reply

    async def call(self, *, messages, **_):
        return LLMCallResult(content=messages[-1]["content"], usage=TokenUsage(input_tokens=1, output_tokens=1))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "done_args",
    [
        {"answer": "", "answer_found": False, "observation_ids": []},
        {"answer": "", "answer_found": False, "directive_compliance": "N/A (abstained)", "observation_ids": []},
    ],
)
async def test_reflect_with_directives_abstains_cleanly_without_verbose_compliance(done_args):
    """Abstaining reflect with bank directives succeeds when directive_compliance is omitted or sentinel."""
    reply = LLMToolCallResult(
        tool_calls=[LLMToolCall(id="d1", name="done", arguments=done_args)],
        finish_reason="tool_calls",
    )
    provider = _DirectiveProvider(reply, answer_found=False)

    result = await run_reflect_agent(
        llm_config=provider,
        bank_id="b",
        query="Any relevant memories?",
        bank_profile={"name": "T", "mission": ""},
        directives=SAMPLE_DIRECTIVES,
        search_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        read_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        search_observations_fn=AsyncMock(return_value={"observations": [{"id": "o1", "text": "unrelated"}]}),
        recall_fn=AsyncMock(return_value={"memories": []}),
        expand_fn=AsyncMock(return_value={"memories": []}),
        has_mental_models=False,
        include_observations=True,
        include_recall=False,
        budget="low",
        max_iterations=3,
        abstain=True,
    )

    assert result.abstained is True
    assert result.text == ""
    done_tool = next(t for t in provider.seen_tools if t["function"]["name"] == "done")
    assert "directive_compliance" not in done_tool["function"]["parameters"]["required"]


@pytest.mark.asyncio
async def test_reflect_with_directives_answers_normally():
    """Answered reflect with bank directives still requires directive_compliance and returns the answer."""
    reply = LLMToolCallResult(
        tool_calls=[
            LLMToolCall(
                id="d1",
                name="done",
                arguments={
                    "answer": "Invoice SKU-42 is billed monthly.",
                    "answer_found": True,
                    "directive_compliance": "Directive 1: no PII. Directive 2: clear. Directive 3: includes SKU.",
                    "observation_ids": [],
                },
            )
        ],
        finish_reason="tool_calls",
    )
    provider = _DirectiveProvider(reply, answer_found=True)

    result = await run_reflect_agent(
        llm_config=provider,
        bank_id="b",
        query="What is the billing SKU?",
        bank_profile={"name": "T", "mission": ""},
        directives=SAMPLE_DIRECTIVES,
        search_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        read_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        search_observations_fn=AsyncMock(return_value={"observations": [{"id": "o1", "text": "SKU-42 monthly"}]}),
        recall_fn=AsyncMock(return_value={"memories": []}),
        expand_fn=AsyncMock(return_value={"memories": []}),
        has_mental_models=False,
        include_observations=True,
        include_recall=False,
        budget="low",
        max_iterations=3,
        abstain=False,
    )

    assert result.abstained is False
    assert "SKU-42" in result.text
    done_tool = next(t for t in provider.seen_tools if t["function"]["name"] == "done")
    assert "directive_compliance" in done_tool["function"]["parameters"]["required"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_compliance",
    [None, "", "   ", "N/A (abstained)"],
)
async def test_abstain_answered_reply_without_directive_compliance_is_rejected_and_reasked(bad_compliance):
    """With abstain=True and bank directives, a non-empty answer with missing/empty/sentinel
    directive_compliance must be rejected by _closing_done_usable and re-asked in _finish."""
    from hindsight_api.engine.reflect.agent import _closing_done_usable, _missing_done_answer

    bad_args: dict = {"answer": "Invoice SKU-42 is billed monthly.", "answer_found": True, "observation_ids": []}
    if bad_compliance is not None:
        bad_args["directive_compliance"] = bad_compliance
    bad_reply = LLMToolCallResult(
        tool_calls=[LLMToolCall(id="d1", name="done", arguments=bad_args)],
        finish_reason="tool_calls",
    )
    good_reply = LLMToolCallResult(
        tool_calls=[
            LLMToolCall(
                id="d2",
                name="done",
                arguments={
                    "answer": "Invoice SKU-42 is billed monthly.",
                    "answer_found": True,
                    "directive_compliance": "Directive 1: no PII. Directive 2: clear. Directive 3: includes SKU.",
                    "observation_ids": [],
                },
            )
        ],
        finish_reason="tool_calls",
    )

    assert _closing_done_usable(bad_reply, False, abstain=True, require_directive_compliance=True) is False
    missing_msg = _missing_done_answer(
        bad_reply.tool_calls[0], "tool_calls", False, abstain=True, require_directive_compliance=True
    )
    assert missing_msg is not None and "directive_compliance" in missing_msg
    assert _closing_done_usable(good_reply, False, abstain=True, require_directive_compliance=True) is True

    class _ReaskProvider:
        def __init__(self):
            self._replies = [
                LLMToolCallResult(
                    tool_calls=[LLMToolCall(id="s1", name="search_observations", arguments={"query": "q"})],
                    finish_reason="tool_calls",
                ),
                LLMToolCallResult(
                    tool_calls=[LLMToolCall(id="r1", name="answer_ready", arguments={"answer_found": True})],
                    finish_reason="tool_calls",
                ),
                bad_reply,
                good_reply,
            ]
            self.calls = 0

        async def call_with_tools(self, **_):
            reply = self._replies[min(self.calls, len(self._replies) - 1)]
            self.calls += 1
            return reply

        async def call(self, *, messages, **_):
            return LLMCallResult(content=messages[-1]["content"], usage=TokenUsage(input_tokens=1, output_tokens=1))

    provider = _ReaskProvider()
    result = await run_reflect_agent(
        llm_config=provider,
        bank_id="b",
        query="What is the billing SKU?",
        bank_profile={"name": "T", "mission": ""},
        directives=SAMPLE_DIRECTIVES,
        search_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        read_mental_models_fn=AsyncMock(return_value={"mental_models": []}),
        search_observations_fn=AsyncMock(return_value={"observations": [{"id": "o1", "text": "SKU-42 monthly"}]}),
        recall_fn=AsyncMock(return_value={"memories": []}),
        expand_fn=AsyncMock(return_value={"memories": []}),
        has_mental_models=False,
        include_observations=True,
        include_recall=False,
        budget="low",
        max_iterations=3,
        abstain=True,
    )

    assert result.abstained is False
    assert "SKU-42" in result.text
    # search_observations + answer_ready + bad done + re-asked good done = 4 calls
    assert provider.calls == 4


def test_select_directives_accepts_typed_directive_entry_models():
    """DirectiveEntry typed models work end-to-end with select_directives and prompt builders."""
    from hindsight_api.engine.reflect.prompts import DirectiveEntry

    entries = [DirectiveEntry.from_raw(d) for d in SAMPLE_DIRECTIVES]
    selected = select_directives(
        entries,
        max_chars=210,
        query="invoice SKU billing cycle",
    )
    assert [e.name for e in selected] == ["Safety Policy", "Billing Terminology"]
    section = build_directives_section(entries)
    assert "1. **Safety Policy**:" in section
    assert "Directives 1-3" in build_directives_reminder(entries)
