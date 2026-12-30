"""Hermes' conversation as a live Hindsight session (``POST .../sessions/{id}``).

Hermes hands its memory provider the turn as OpenAI-style messages, which is the format the
session API takes, so the messages go through as they are, each with an id the provider derives
from the turn. Hindsight then saves each turn into memory (no per-turn retain from this side) and,
with the live session on, writes thoughts back when memory records a decision the turn goes against.
The provider hands those thoughts to the agent with the context it injects before each turn.

Plain request/response over stdlib HTTP: it runs on Hermes' sync worker threads, and works against
any server version (an older one answers 404 and the provider falls back to its per-turn retain).
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import quote

from hermes_cli.urllib_security import open_credentialed_url
from pydantic import BaseModel

logger = logging.getLogger(__name__)


@dataclass
class SessionThought:
    seq: int
    text: str
    # The bank-wide number the server matches the agent's verdict line by (seq only counts within the
    # session, so naming a thought by it credited the wrong thought or none). 0 from a server before numbers.
    number: int = 0
    quote: str = ""
    document_id: str = ""


@dataclass
class AppendResult:
    supported: bool
    thoughts: list[SessionThought] = field(default_factory=list)
    checking: bool = False


class SessionOptions(BaseModel):
    """How the session is set up (the API's ``session`` field), sent until the first append succeeds."""

    document_id: str
    # The server's names: ``thoughts`` turns the watcher on, ``document`` saves the turns into memory.
    # This sent ``live`` / ``retain`` before, which the server never knew: no Hermes session got a
    # thought, and ``auto_retain: false`` still saved every turn.
    thoughts: bool = False
    document: bool = True
    metadata: dict[str, str] = {}
    context: str | None = None
    strategy: str | None = None
    tags: list[str] | None = None
    observation_scopes: str | list[list[str]] | None = None


class _AppendBody(BaseModel):
    # OpenAI-style messages, passed through as Hermes built them.
    messages: list[dict[str, Any]]
    acked_thought: int
    turn_end: bool | None = None
    session: SessionOptions | None = None


class _ThoughtSource(BaseModel):
    quote: str = ""
    document_id: str = ""


class _Thought(BaseModel):
    seq: int
    number: int = 0  # absent on a server before bank-wide thought numbers
    text: str = ""
    source: _ThoughtSource | None = None


class _AppendReply(BaseModel):
    thoughts: list[_Thought] = []
    checking: bool = False


_DEFAULT_MAX_QUEUE_SIZE = 32


@dataclass
class _QueuedAppend:
    messages: list[dict[str, Any]]
    turn_end: bool = False
    timeout: float | None = None
    on_success: Callable[[], None] | None = None


class SessionLink:
    """One Hermes session's link to its Hindsight session. Thoughts are handed over until acknowledged:
    ``take_thoughts`` returns the ones not delivered yet, and the next request acknowledges them.

    Mid-turn live events (turn starts, tool results) are enqueued via ``enqueue_append`` onto a bounded
    per-session FIFO queue drained by a lazy daemon worker so the agent loop never blocks on network I/O."""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        bank_id: str,
        session_id: str,
        options: SessionOptions,
        timeout: float = 10.0,
        max_queue_size: int = _DEFAULT_MAX_QUEUE_SIZE,
    ) -> None:
        self._url = (
            f"{api_url.rstrip('/')}/v1/default/banks/{quote(bank_id, safe='')}/sessions/{quote(session_id, safe='')}"
        )
        self._session_id = session_id
        self._api_key = api_key
        self._options: SessionOptions | None = options  # sent until the first append succeeds
        self._timeout = timeout
        self._max_queue_size = max(1, int(max_queue_size))
        self._acked = 0
        self._pending: list[SessionThought] = []
        self._lock = threading.Lock()
        self._queue_cond = threading.Condition()
        self._queue: deque[_QueuedAppend] = deque()
        self._worker: threading.Thread | None = None
        self._in_flight = False
        self._closed = False
        self.supported = True

    def _ensure_worker_locked(self) -> None:
        """Start the single per-session daemon worker thread (caller holds ``self._queue_cond``)."""
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name=f"hindsight-session-{self._session_id[:8]}",
            )
            self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            with self._queue_cond:
                while not self._queue and not self._closed:
                    self._queue_cond.wait()
                if not self._queue and self._closed:
                    return
                item = self._queue.popleft()
                self._in_flight = True
            try:
                if self.supported:
                    res = self.append(item.messages, turn_end=item.turn_end, timeout=item.timeout)
                    if res.supported and item.on_success is not None:
                        item.on_success()
            except Exception as exc:
                logger.warning("Hindsight session: async append failed: %s", exc)
            finally:
                with self._queue_cond:
                    self._in_flight = False
                    if not self.supported:
                        self._queue.clear()
                    self._queue_cond.notify_all()

    def enqueue_append(
        self,
        messages: list[dict[str, Any]] | None = None,
        *,
        turn_end: bool = False,
        timeout: float | None = None,
        on_success: Callable[[], None] | None = None,
    ) -> bool:
        """Enqueue an append on this session's ordered background worker without blocking.

        Returns False and drops the event if the link is closed, unsupported, or the bounded queue
        is full (an offline backend cannot grow memory without bound; ``_sync_session_turn`` sends
        the complete turn at turn end).
        """
        with self._queue_cond:
            if self._closed or not self.supported:
                return False
            if len(self._queue) >= self._max_queue_size:
                logger.debug(
                    "Hindsight session %s async queue full (%d); dropping mid-turn event",
                    self._session_id,
                    self._max_queue_size,
                )
                return False
            self._queue.append(
                _QueuedAppend(
                    messages=list(messages or []),
                    turn_end=turn_end,
                    timeout=timeout,
                    on_success=on_success,
                )
            )
            self._ensure_worker_locked()
            self._queue_cond.notify_all()
            return True

    def flush(self, timeout: float | None = None, *, drop_pending_on_timeout: bool = False) -> bool:
        """Wait until queued mid-turn appends (and any in-flight worker request) finish.

        Returns True when drained, False on timeout. When ``drop_pending_on_timeout`` is True,
        unstarted queued items are cleared on timeout so they cannot race after a turn-end append.
        """
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._queue_cond:
            while self._queue or self._in_flight:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if drop_pending_on_timeout:
                            self._queue.clear()
                        return False
                    self._queue_cond.wait(timeout=remaining)
                else:
                    self._queue_cond.wait()
            return True

    def close(self, timeout: float = 2.0) -> None:
        """Stop accepting new queued appends, drain pending items up to ``timeout``, and stop the worker."""
        with self._queue_cond:
            self._closed = True
            self._queue_cond.notify_all()
        self.flush(timeout=timeout, drop_pending_on_timeout=True)
        with self._queue_cond:
            self._queue_cond.notify_all()

    def append(
        self, messages: list[dict[str, Any]] | None = None, *, turn_end: bool = False, timeout: float | None = None
    ) -> AppendResult:
        with self._lock:
            acked = self._acked
            options = self._options
        body = _AppendBody(
            messages=messages or [], acked_thought=acked, turn_end=turn_end or None, session=options
        )
        req = urllib.request.Request(self._url, data=body.model_dump_json(exclude_none=True).encode(), method="POST")
        req.add_header("Content-Type", "application/json")
        if self._api_key:
            req.add_header("Authorization", f"Bearer {self._api_key}")
        try:
            # Hermes' opener: a redirect to another host does not get the Authorization header (the API key).
            with open_credentialed_url(req, timeout=self._timeout if timeout is None else timeout) as resp:
                reply = _AppendReply.model_validate_json(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            if e.code in (404, 405):
                # A server without sessions: the provider goes back to its own per-turn retain.
                self.supported = False
                return AppendResult(supported=False)
            raise
        thoughts = [
            SessionThought(
                seq=n.seq,
                text=n.text,
                number=n.number,
                quote=n.source.quote if n.source else "",
                document_id=n.source.document_id if n.source else "",
            )
            for n in reply.thoughts
        ]
        with self._lock:
            self._options = None
            known = {n.seq for n in self._pending}
            self._pending += [n for n in thoughts if n.seq not in known]
        return AppendResult(supported=True, thoughts=thoughts, checking=reply.checking)

    def take_thoughts(self) -> list[SessionThought]:
        """The thoughts not handed over yet: asks the session once (never waits for a running check; a
        thought not back yet reaches the agent on a later tool result or turn). A ``wait_s`` that polled
        while a check ran was dropped: it only delayed replies for a thought that rarely came in time."""
        self.flush(timeout=2.0)
        self.append()
        return self.pop_thoughts()

    def pop_thoughts(self) -> list[SessionThought]:
        """The thoughts earlier requests brought back and not handed over yet, without asking again."""
        with self._lock:
            thoughts, self._pending = self._pending, []
            if thoughts:
                self._acked = max(self._acked, *(n.seq for n in thoughts))
        return thoughts


# The same lines the coding-agents plugin asks for. Until 2026-12-18 Hermes asked for its own
# "From Hindsight memory (live session #N)" and "Hindsight note (live session #N)", from before
# notes were renamed thoughts; the server still reads those for older plugin versions.
THOUGHT_CREDIT = "> **Thanks to Hindsight thought #<number>**,"
# Every thought is mentioned, so the user sees Hindsight at work even when it had nothing to add; the
# server counts both lines (the session's verdicts).
THOUGHT_DISMISS = "> Hindsight thought #<number> —"


def thoughts_block(thoughts: list[SessionThought]) -> str:
    """The thoughts as the context block the agent reads before its turn."""
    lines = [
        "# Hindsight live session",
        "Thoughts from this project's memory about what you are doing now. Check the quoted source before acting on one.",
        # The same credit the plugin's recall asks for, so the user sees memory at work.
        "Tell the user about every thought, one line each, naming it by its number: one that shaped what you do, starting with "
        f'"{THOUGHT_CREDIT} <what it told you>"; one you did not need, starting with '
        f'"{THOUGHT_DISMISS} <what it said>; all clear: <why>". '
        "Never use the first line for a thought you did not use.",
    ]
    for n in thoughts:
        lines.append(f"\n- Hindsight thought #{n.number or n.seq}: {n.text}")
        if n.quote:
            lines.append(f'  Source ({n.document_id}): "{n.quote}"')
    return "\n".join(lines)


def tool_call_messages(turn: int | str, call_id: str, name: str, args: Any, result: Any) -> list[dict[str, Any]]:
    """One tool call and its result, sent as soon as the tool returns so the live session sees it mid-turn."""
    return [
        {
            "id": f"t{turn}:call:{call_id}",
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": args or {}}}],
        },
        {"id": f"t{turn}:result:{call_id}", "role": "tool", "tool_call_id": call_id, "content": str(result)},
    ]


def turn_messages(
    messages: list[dict[str, Any]], turn: int | str, sent_calls: set[str] = frozenset()
) -> list[dict[str, Any]]:
    """This turn's messages (from its user message on), each with an id derived from the turn and its
    place in it: sending a turn twice stores it once, and the user message gets the same id the turn
    start already sent it with. Tool calls in ``sent_calls`` went in live as they ran
    (``tool_call_messages``) and are left out, along with their results."""
    start = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
    out = []
    for k, m in enumerate(messages[start:]):
        if m.get("role") not in ("user", "assistant", "tool", "system"):
            continue
        if m.get("role") == "tool" and m.get("tool_call_id") in sent_calls:
            continue
        if m.get("tool_calls"):
            calls = [c for c in m["tool_calls"] if c.get("id") not in sent_calls]
            if not calls and not m.get("content"):
                continue
            m = {**m, "tool_calls": calls} if calls else {k2: v for k2, v in m.items() if k2 != "tool_calls"}
        out.append({**m, "id": f"t{turn}:{k}"})
    return out
