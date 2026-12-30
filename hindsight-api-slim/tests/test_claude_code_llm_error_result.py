"""Regression test for surfacing the CLI's real error text (issue #2702).

The Claude Code CLI can report a failure with ``is_error=True`` while
``subtype`` still reads ``"success"``, putting the actual detail in
``result`` — e.g. quota exhaustion:

    {"type":"result","subtype":"success","is_error":true,
     "api_error_status":429,
     "result":"You've hit your weekly limit · resets Jul 18, 12pm (UTC)"}

The Agent SDK's fallback exception is built from ``errors`` (empty here)
or ``subtype``, producing the misleading "Claude Code returned an error
result: success". These tests assert that both provider call paths inspect
the ResultMessage directly and raise with the CLI's actual error text.

A limit message that names its reset time, like the one above, is raised as
``ProviderRateLimitResetError`` so the worker parks the task until then (#5394);
any other error text stays a ``RuntimeError``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from hindsight_api.engine.llm_interface import ProviderRateLimitResetError
from hindsight_api.engine.providers.claude_code_llm import _limit_reset_at

QUOTA_ERROR_TEXT = "You've hit your weekly limit · resets Jul 18, 12pm (UTC)"
OTHER_ERROR_TEXT = "API Error: 500 Internal server error"


class _StructuredResponse(BaseModel):
    fact: str


@dataclass
class _FakeOptions:
    """Stand-in for ClaudeAgentOptions; captures kwargs without importing SDK."""

    system_prompt: str | None = None
    max_turns: int | None = None
    allowed_tools: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    mcp_servers: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    cwd: str | None = None
    setting_sources: list[str] | None = None
    settings: str | None = None


class _FakeAssistantMessage:
    def __init__(self, content: list[Any]) -> None:
        self.content = content
        self.usage = None


class _FakeTextBlock:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResultMessage:
    def __init__(self, subtype: str, is_error: bool, result: str | None) -> None:
        self.subtype = subtype
        self.is_error = is_error
        self.result = result
        self.usage = None


def _instantiate_provider():
    from hindsight_api.engine.providers.claude_code_llm import ClaudeCodeLLM

    return ClaudeCodeLLM(
        provider="claude-code",
        api_key="",
        base_url="",
        model="claude-haiku-4-5",
        reasoning_effort="low",
    )


@pytest.mark.asyncio
async def test_call_raises_with_result_text_on_error_result(monkeypatch):
    """call() must surface ResultMessage.result, not the 'success' subtype."""
    import claude_agent_sdk

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeResultMessage(subtype="success", is_error=True, result=OTHER_ERROR_TEXT)

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    provider = _instantiate_provider()
    with pytest.raises(RuntimeError) as excinfo:
        await provider.call(
            messages=[{"role": "user", "content": "hi"}],
            max_retries=0,
            scope="test",
        )

    assert OTHER_ERROR_TEXT in str(excinfo.value)
    assert "error result: success" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_call_falls_back_to_subtype_when_result_empty(monkeypatch):
    """With no result text, the subtype is still better than nothing."""
    import claude_agent_sdk

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeResultMessage(subtype="error_max_turns", is_error=True, result=None)

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    provider = _instantiate_provider()
    with pytest.raises(RuntimeError, match="error_max_turns"):
        await provider.call(
            messages=[{"role": "user", "content": "hi"}],
            max_retries=0,
            scope="test",
        )


@pytest.mark.asyncio
async def test_call_ignores_non_error_result_message(monkeypatch):
    """A normal is_error=False ResultMessage must not affect the response."""
    import claude_agent_sdk

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    provider = _instantiate_provider()
    result = (
        await provider.call(
            messages=[{"role": "user", "content": "hi"}],
            max_retries=0,
            scope="test",
        )
    ).content

    assert result == "ok"


@pytest.mark.asyncio
async def test_call_records_span_for_unvalidated_dict(monkeypatch):
    """skip_validation returns a dict, which must still be serialized into the span."""
    import claude_agent_sdk

    import hindsight_api.tracing as tracing

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text='{"fact": "x"}')])
        yield _FakeResultMessage(subtype="success", is_error=False, result='{"fact": "x"}')

    span_recorder = MagicMock()
    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    monkeypatch.setattr(tracing, "get_span_recorder", lambda: span_recorder)

    result = (
        await _instantiate_provider().call(
            messages=[{"role": "user", "content": "extract facts"}],
            response_format=_StructuredResponse,
            skip_validation=True,
            max_retries=0,
            scope="retain_extract_facts",
        )
    ).content

    assert result == {"fact": "x"}
    assert span_recorder.record_llm_call.call_args.kwargs["response_content"] == '{"fact": "x"}'


@pytest.mark.asyncio
async def test_call_survives_span_recorder_failure(monkeypatch):
    """A raising span recorder must be logged, never break the call (best-effort, #3025)."""
    import claude_agent_sdk

    import hindsight_api.tracing as tracing

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    span_recorder = MagicMock()
    span_recorder.record_llm_call.side_effect = RuntimeError("recorder exploded")
    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    monkeypatch.setattr(tracing, "get_span_recorder", lambda: span_recorder)

    result = (
        await _instantiate_provider().call(
            messages=[{"role": "user", "content": "hi"}],
            max_retries=0,
            scope="test",
        )
    ).content

    assert result == "ok"
    span_recorder.record_llm_call.assert_called_once()


@pytest.mark.asyncio
async def test_call_keeps_a_fence_marker_inside_a_json_value(monkeypatch):
    """A ``` inside a string value must not cut the payload short (#4819)."""
    import claude_agent_sdk

    fenced = '```json\n{"fact": "wrap it in ```json fences"}\n```'

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text=fenced)])
        yield _FakeResultMessage(subtype="success", is_error=False, result=fenced)

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    result = (
        await _instantiate_provider().call(
            messages=[{"role": "user", "content": "extract facts"}],
            response_format=_StructuredResponse,
            max_retries=0,
            scope="retain_extract_facts",
        )
    ).content

    assert result.fact == "wrap it in ```json fences"


@pytest.mark.asyncio
async def test_call_repairs_a_trailing_comma_without_a_retry(monkeypatch):
    """#7231: the repair runs on the first reply, not only once the retries are spent."""
    import claude_agent_sdk

    reply = '{"fact": "alpha",}'
    queries = 0

    async def fake_query(prompt: str, options: _FakeOptions):
        nonlocal queries
        queries += 1
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text=reply)])
        yield _FakeResultMessage(subtype="success", is_error=False, result=reply)

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    result = (
        await _instantiate_provider().call(
            messages=[{"role": "user", "content": "extract facts"}],
            response_format=_StructuredResponse,
            max_retries=2,
            initial_backoff=0,
            scope="retain_extract_facts",
        )
    ).content

    assert result == _StructuredResponse(fact="alpha")
    assert queries == 1


@pytest.mark.asyncio
async def test_call_turns_a_subscription_limit_into_a_reset_time(monkeypatch):
    """#5394: a session limit must reach the worker as its defer signal, raised on the
    first attempt — retrying inside the backoff cannot outlast the limit."""
    import claude_agent_sdk

    calls = 0

    async def fake_query(prompt: str, options: _FakeOptions):
        nonlocal calls
        calls += 1
        yield _FakeResultMessage(
            subtype="success", is_error=True, result="You've hit your session limit · resets 12:20am (UTC)"
        )

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    with pytest.raises(ProviderRateLimitResetError) as excinfo:
        await _instantiate_provider().call(messages=[{"role": "user", "content": "hi"}], max_retries=2, scope="test")

    assert calls == 1
    assert excinfo.value.retry_at > datetime.now(UTC)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The field report: a bare time means its next occurrence, here after midnight.
        ("You've hit your session limit · resets 12:20am (UTC)", datetime(2026, 10, 4, 0, 20, tzinfo=UTC)),
        ("You've hit your limit · resets 11pm (UTC)", datetime(2026, 10, 3, 23, 0, tzinfo=UTC)),
        ("You've hit your weekly limit · resets Oct 9, 5pm (Europe/Rome)", datetime(2026, 10, 9, 15, 0, tzinfo=UTC)),
        # A date already past this year is next year's.
        (QUOTA_ERROR_TEXT, datetime(2027, 7, 18, 12, 0, tzinfo=UTC)),
        # No usable reset time: stay an ordinary error.
        ("You've hit your limit · resets 11pm (Nowhere/Zone)", None),
        (OTHER_ERROR_TEXT, None),
    ],
)
def test_limit_reset_at(text, expected):
    assert _limit_reset_at(text, datetime(2026, 10, 3, 22, 10, tzinfo=UTC)) == expected


@pytest.mark.asyncio
async def test_call_repairs_an_unescaped_quote_once_retries_are_spent(monkeypatch):
    """A quotation copied verbatim repeats on every retry; the last attempt repairs it (#5472)."""
    import claude_agent_sdk

    broken = '{"fact": "He said the intuition "one spec at a time" was right"}'

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text=broken)])
        yield _FakeResultMessage(subtype="success", is_error=False, result=broken)

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    result = (
        await _instantiate_provider().call(
            messages=[{"role": "user", "content": "extract facts"}],
            response_format=_StructuredResponse,
            max_retries=0,
            scope="retain_extract_facts",
        )
    ).content

    assert result.fact == 'He said the intuition "one spec at a time" was right'


def test_startup_warns_about_subscription_terms(caplog):
    """Starting the provider points operators at the Terms of Service notice (#5444)."""
    with caplog.at_level("WARNING", logger="hindsight_api.engine.providers.claude_code_llm"):
        _instantiate_provider()
    assert any("Anthropic's terms" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_call_reports_usage_from_result_message(monkeypatch):
    """call() reports the CLI's billed usage, cache reads and writes counted as input (#5541)."""
    import claude_agent_sdk

    result_message = _FakeResultMessage(subtype="success", is_error=False, result="ok")
    result_message.usage = {
        "input_tokens": 10,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 200,
        "output_tokens": 30,
    }

    async def fake_query(prompt: str, options: _FakeOptions):
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield result_message

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    usage = (await _instantiate_provider().call(messages=[{"role": "user", "content": "hi"}], max_retries=0)).usage

    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens, usage.cached_tokens) == (1210, 30, 1240, 1000)


@pytest.mark.asyncio
async def test_call_fails_fast_on_os_e2big_without_retry(monkeypatch):
    """OS errno.E2BIG must fail on attempt 1 with zero retries and zero backoff sleep."""
    import asyncio
    import errno

    import claude_agent_sdk

    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    async def fake_query(prompt, options: _FakeOptions):
        nonlocal attempts
        attempts += 1
        raise OSError(errno.E2BIG, "Argument list too long")
        yield  # pragma: no cover

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    with pytest.raises(OSError) as excinfo:
        await _instantiate_provider().call(
            messages=[{"role": "user", "content": "hi"}],
            max_retries=5,
            initial_backoff=1.0,
            scope="reflect",
        )

    assert excinfo.value.errno == errno.E2BIG
    assert attempts == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_call_fails_fast_on_wrapped_cli_connection_error_e2big(monkeypatch):
    """Wrapped CLIConnectionError containing 'Argument list too long' must fail fast without retrying."""
    import asyncio

    import claude_agent_sdk

    class FakeCLIConnectionError(Exception):
        pass

    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    async def fake_query(prompt, options: _FakeOptions):
        nonlocal attempts
        attempts += 1
        raise FakeCLIConnectionError("Failed to start Claude Code: [Errno 7] Argument list too long")
        yield  # pragma: no cover

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    with pytest.raises(FakeCLIConnectionError, match="Argument list too long"):
        await _instantiate_provider().call(
            messages=[{"role": "user", "content": "hi"}],
            max_retries=4,
            initial_backoff=1.0,
            scope="reflect",
        )

    assert attempts == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_call_streams_oversized_user_prompt_via_stdin(monkeypatch):
    """A user prompt exceeding _MAX_ARGV_BYTES is streamed via AsyncIterable instead of a raw str."""
    import claude_agent_sdk

    from hindsight_api.engine.providers.claude_code_llm import _MAX_ARGV_BYTES

    captured: dict[str, Any] = {}

    async def fake_query(prompt, options: _FakeOptions):
        captured["prompt_is_str"] = isinstance(prompt, str)
        captured["system_prompt"] = options.system_prompt
        items = [item async for item in prompt]
        captured["streamed_items"] = items
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    big_user = "u" * (_MAX_ARGV_BYTES + 1024)
    result = (
        await _instantiate_provider().call(
            messages=[
                {"role": "system", "content": "short system"},
                {"role": "user", "content": big_user},
            ],
            max_retries=0,
            scope="reflect",
        )
    ).content

    assert result == "ok"
    assert captured["prompt_is_str"] is False
    assert captured["system_prompt"] == "short system"
    assert len(captured["streamed_items"]) == 1
    assert captured["streamed_items"][0]["message"]["content"] == big_user


@pytest.mark.asyncio
async def test_call_folds_oversized_system_prompt_into_stdin_stream(monkeypatch):
    """A system prompt exceeding _MAX_ARGV_BYTES is folded into the stdin stream so --system-prompt is empty."""
    import claude_agent_sdk

    from hindsight_api.engine.providers.claude_code_llm import _MAX_ARGV_BYTES

    captured: dict[str, Any] = {}

    async def fake_query(prompt, options: _FakeOptions):
        captured["prompt_is_str"] = isinstance(prompt, str)
        captured["system_prompt"] = options.system_prompt
        items = [item async for item in prompt]
        captured["streamed_content"] = items[0]["message"]["content"]
        yield _FakeAssistantMessage(content=[_FakeTextBlock(text="ok")])
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)

    big_system = "s" * (_MAX_ARGV_BYTES + 2048)
    result = (
        await _instantiate_provider().call(
            messages=[
                {"role": "system", "content": big_system},
                {"role": "user", "content": "hello"},
            ],
            max_retries=0,
            scope="reflect",
        )
    ).content

    assert result == "ok"
    assert captured["prompt_is_str"] is False
    assert captured["system_prompt"] is None
    assert big_system in captured["streamed_content"]
    assert "hello" in captured["streamed_content"]


@pytest.mark.asyncio
async def test_call_fails_fast_when_oversized_and_stdin_streaming_unsupported(monkeypatch):
    """When stdin streaming is not supported, oversized payloads raise ClaudeCodePayloadTooLargeError immediately."""
    import asyncio

    import claude_agent_sdk

    from hindsight_api.engine.providers.claude_code_llm import _MAX_ARGV_BYTES, ClaudeCodePayloadTooLargeError

    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    async def str_only_query(prompt: str, options: _FakeOptions):
        nonlocal calls
        calls += 1
        yield _FakeResultMessage(subtype="success", is_error=False, result="ok")

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "AssistantMessage", _FakeAssistantMessage)
    monkeypatch.setattr(claude_agent_sdk, "TextBlock", _FakeTextBlock)
    monkeypatch.setattr(claude_agent_sdk, "ResultMessage", _FakeResultMessage)
    monkeypatch.setattr(claude_agent_sdk, "query", str_only_query)

    with pytest.raises(ClaudeCodePayloadTooLargeError, match="exceeds safe CLI argv limit"):
        await _instantiate_provider().call(
            messages=[{"role": "user", "content": "x" * (_MAX_ARGV_BYTES + 512)}],
            max_retries=3,
            scope="reflect",
        )

    assert calls == 0
    assert sleeps == []
