"""Hermes' conversation as a live Hindsight session (``POST .../sessions/{id}``).

Hermes hands its memory provider the turn as OpenAI-style messages, which is the format the
session API takes, so the messages go through as they are, each with an id the provider derives
from the turn. Hindsight then saves each turn into memory (no per-turn retain from this side) and,
with the live session on, writes thoughts back when memory records a decision the turn goes against.
The provider hands those thoughts to the agent with the context it injects before each turn.

Async HTTP over ``aiohttp`` on the shared Hindsight event loop: mid-turn events drain from a
bounded per-session FIFO queue without spawning per-session threads, cross-origin redirects strip
credentials, and an older server answering 404 falls back to per-turn retain.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import ipaddress
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import quote, urljoin, urlparse, urlsplit
from weakref import WeakKeyDictionary

import aiohttp
from pydantic import BaseModel

logger = logging.getLogger(__name__)

_CROSS_ORIGIN_SAFE_HEADERS = frozenset({"accept", "user-agent"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_MAX_REDIRECTS = 10
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_DEFAULT_MAX_QUEUE_SIZE = 32

_fallback_loop_lock = threading.Lock()
_fallback_loop: asyncio.AbstractEventLoop | None = None
_loop_sessions: WeakKeyDictionary[asyncio.AbstractEventLoop, aiohttp.ClientSession] = WeakKeyDictionary()


class SessionHTTPError(Exception):
    """Non-2xx HTTP response from the Hindsight sessions endpoint."""

    def __init__(self, status: int, message: str = "") -> None:
        self.status = status
        super().__init__(f"HTTP {status}: {message}" if message else f"HTTP {status}")


@dataclass(frozen=True)
class _CredentialScope:
    """Normalized origin and loopback-proxy scope used to decide whether credentials survive a redirect."""

    scheme: str
    host: str
    port: int | None
    direct_loopback: bool


@dataclass(frozen=True)
class _HTTPResponse:
    """Status code and raw response body from an async session HTTP request."""

    status: int
    body: bytes


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.strip().lower()
    if host in ("localhost", "localhost."):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _credential_scope(url: str) -> _CredentialScope:
    """Origin plus whether a plaintext ``http://`` hop dials loopback directly (matches Hermes' urllib_security)."""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    port = parsed.port if parsed.port is not None else _DEFAULT_PORTS.get(scheme)
    host = (parsed.hostname or "").lower().rstrip(".")
    raw_host = (urlsplit(url).hostname or "").lower()
    dials_loopback = raw_host in ("localhost", "localhost.") or _is_loopback_host(raw_host)
    return _CredentialScope(scheme=scheme, host=host, port=port, direct_loopback=scheme == "http" and dials_loopback)


def _get_fallback_loop() -> asyncio.AbstractEventLoop:
    """Shared fallback event loop when SessionLink is instantiated directly without a loop_getter."""
    global _fallback_loop
    with _fallback_loop_lock:
        if _fallback_loop is not None and _fallback_loop.is_running():
            return _fallback_loop
        loop = _fallback_loop = asyncio.new_event_loop()
        threading.Thread(
            target=lambda: (asyncio.set_event_loop(loop), loop.run_forever()),
            daemon=True,
            name="hindsight-sessions-loop",
        ).start()
        return loop


def _get_loop_session(loop: asyncio.AbstractEventLoop) -> aiohttp.ClientSession:
    """Return a single lazily created aiohttp.ClientSession bound to *loop* (must be called on *loop*)."""
    session = _loop_sessions.get(loop)
    if session is None or session.closed:
        session = aiohttp.ClientSession()
        _loop_sessions[loop] = session
    return session


def _close_loop_sessions() -> None:
    for loop, session in list(_loop_sessions.items()):
        if not session.closed and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(session.close(), loop).result(timeout=1.0)
            except Exception:
                pass


atexit.register(_close_loop_sessions)


async def _post_json_credentialed(
    session: aiohttp.ClientSession,
    url: str,
    payload: bytes,
    headers: dict[str, str],
    *,
    timeout: float,
) -> _HTTPResponse:
    """POST *payload* with manual redirect handling that strips credentials on any cross-origin hop.

    Enforces *timeout* as a total wall-clock deadline across redirects, response headers, and body read.
    """
    original_scope = _credential_scope(url)
    current_url = url
    current_method = "POST"
    current_data: bytes | None = payload
    current_headers = dict(headers)
    deadline = time.monotonic() + max(0.01, timeout)

    for _ in range(_MAX_REDIRECTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"session request timed out after {timeout:.2f}s")
        req_timeout = aiohttp.ClientTimeout(total=remaining)
        async with session.request(
            current_method,
            current_url,
            data=current_data,
            headers=current_headers,
            allow_redirects=False,
            timeout=req_timeout,
        ) as resp:
            if resp.status in _REDIRECT_STATUSES:
                location = resp.headers.get("Location")
                if not location:
                    body = await resp.read()
                    return _HTTPResponse(status=resp.status, body=body)
                target_url = urljoin(current_url, location)
                if resp.status in (301, 302, 303):
                    current_method = "GET"
                    current_data = None
                    current_headers = {k: v for k, v in current_headers.items() if k.lower() != "content-type"}
                if _credential_scope(target_url) != original_scope:
                    safe = _CROSS_ORIGIN_SAFE_HEADERS | (
                        frozenset({"content-type"}) if current_data is not None else frozenset()
                    )
                    current_headers = {k: v for k, v in current_headers.items() if k.lower() in safe}
                current_url = target_url
                continue
            body = await resp.read()
            return _HTTPResponse(status=resp.status, body=body)
    raise SessionHTTPError(310, "too many redirects")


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


@dataclass
class _QueuedAppend:
    messages: list[dict[str, Any]]
    turn_end: bool = False
    timeout: float | None = None
    on_success: Callable[[], None] | None = None
    tag: str | None = None


class SessionLink:
    """One Hermes session's link to its Hindsight session. Thoughts are handed over until acknowledged:
    ``take_thoughts`` returns the ones not delivered yet, and the next request acknowledges them.

    Mid-turn live events (turn starts, tool results) are enqueued via ``enqueue_append`` onto a bounded
    per-session FIFO queue drained asynchronously on the shared event loop (no per-session threads)."""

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
        loop_getter: Callable[[], asyncio.AbstractEventLoop] | None = None,
    ) -> None:
        self._url = (
            f"{api_url.rstrip('/')}/v1/default/banks/{quote(bank_id, safe='')}/sessions/{quote(session_id, safe='')}"
        )
        self._session_id = session_id
        self._api_key = api_key
        self._options: SessionOptions | None = options  # sent until the first append succeeds
        self._timeout = timeout
        self._max_queue_size = max(1, int(max_queue_size))
        self._loop_getter = loop_getter or _get_fallback_loop
        self._acked = 0
        self._pending: list[SessionThought] = []
        self._lock = threading.Lock()
        self._queue_cond = threading.Condition()
        self._queue: deque[_QueuedAppend] = deque()
        self._drain_scheduled = False
        self._in_flight = False
        self._in_flight_tag: str | None = None
        self._closed = False
        self.supported = True

    def _schedule_drain_locked(self) -> None:
        """Schedule the single per-session async drain task on the shared loop (caller holds ``self._queue_cond``)."""
        if self._drain_scheduled:
            return
        self._drain_scheduled = True
        loop = self._loop_getter()

        def _start() -> None:
            loop.create_task(self._drain_queue())

        try:
            loop.call_soon_threadsafe(_start)
        except RuntimeError:
            self._drain_scheduled = False

    async def _drain_queue(self) -> None:
        while True:
            with self._queue_cond:
                if not self._queue:
                    self._drain_scheduled = False
                    self._queue_cond.notify_all()
                    return
                item = self._queue.popleft()
                self._in_flight = True
                self._in_flight_tag = item.tag
            try:
                if self.supported:
                    res = await self._async_append(item.messages, turn_end=item.turn_end, timeout=item.timeout)
                    if res.supported and item.on_success is not None:
                        item.on_success()
            except Exception as exc:
                logger.warning("Hindsight session: async append failed: %s", exc)
            finally:
                with self._queue_cond:
                    self._in_flight = False
                    self._in_flight_tag = None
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
        tag: str | None = None,
    ) -> bool:
        """Enqueue an append on this session's ordered async queue without blocking.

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
                    tag=tag,
                )
            )
            self._schedule_drain_locked()
            self._queue_cond.notify_all()
            return True

    def in_flight_tags(self) -> set[str]:
        """Return tags of any currently in-flight or still-queued appends."""
        with self._queue_cond:
            tags: set[str] = set()
            if self._in_flight_tag is not None:
                tags.add(self._in_flight_tag)
            for item in self._queue:
                if item.tag is not None:
                    tags.add(item.tag)
            return tags

    def flush(self, timeout: float | None = None, *, drop_pending_on_timeout: bool = False) -> bool:
        """Wait until queued mid-turn appends (and any in-flight request) finish.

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
        """Stop accepting new queued appends and drain pending items up to ``timeout``."""
        with self._queue_cond:
            self._closed = True
            self._queue_cond.notify_all()
        self.flush(timeout=timeout, drop_pending_on_timeout=True)
        with self._queue_cond:
            self._queue_cond.notify_all()

    async def _async_append(
        self, messages: list[dict[str, Any]] | None = None, *, turn_end: bool = False, timeout: float | None = None
    ) -> AppendResult:
        with self._lock:
            acked = self._acked
            options = self._options
        body = _AppendBody(messages=messages or [], acked_thought=acked, turn_end=turn_end or None, session=options)
        payload = body.model_dump_json(exclude_none=True).encode("utf-8")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        effective_timeout = self._timeout if timeout is None else timeout
        loop = asyncio.get_running_loop()
        session = _get_loop_session(loop)
        response = await asyncio.wait_for(
            _post_json_credentialed(session, self._url, payload, headers, timeout=effective_timeout),
            timeout=effective_timeout,
        )
        if response.status in (404, 405):
            # A server without sessions: the provider goes back to its own per-turn retain.
            self.supported = False
            return AppendResult(supported=False)
        if response.status >= 400:
            raise SessionHTTPError(response.status, response.body[:200].decode("utf-8", errors="replace"))
        reply = _AppendReply.model_validate_json(response.body or b"{}")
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
            # Drop thoughts already acknowledged/delivered while this request was in flight.
            self._pending += [n for n in thoughts if n.seq > self._acked and n.seq not in known]
        return AppendResult(supported=True, thoughts=thoughts, checking=reply.checking)

    def append(
        self, messages: list[dict[str, Any]] | None = None, *, turn_end: bool = False, timeout: float | None = None
    ) -> AppendResult:
        """Send an append on the shared event loop, enforcing *timeout* as a total wall-clock deadline."""
        effective_timeout = self._timeout if timeout is None else timeout
        loop = self._loop_getter()
        future = asyncio.run_coroutine_threadsafe(
            self._async_append(messages, turn_end=turn_end, timeout=effective_timeout),
            loop,
        )
        try:
            return future.result(timeout=effective_timeout + 0.5)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"session append timed out after {effective_timeout:.2f}s") from exc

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
    messages: list[dict[str, Any]],
    turn: int | str,
    sent_calls: set[str] = frozenset(),
    live_calls: set[str] = frozenset(),
) -> list[dict[str, Any]]:
    """This turn's messages (from its user message on), each with an id derived from the turn and its
    place in it: sending a turn twice stores it once, and the user message gets the same id the turn
    start already sent it with. Tool calls in ``sent_calls`` went in live as they ran
    (``tool_call_messages``) and are left out, along with their results. Tool calls in ``live_calls``
    are still in flight from a mid-turn send, so they are emitted under the same ``t<turn>:call:<id>``
    / ``t<turn>:result:<id>`` ids so the server deduplicates rather than saving two copies."""
    start = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
    out = []
    for k, m in enumerate(messages[start:]):
        if m.get("role") not in ("user", "assistant", "tool", "system"):
            continue
        if m.get("role") == "tool":
            tcid = m.get("tool_call_id")
            if tcid in sent_calls:
                continue
            if tcid and tcid in live_calls:
                out.append({**m, "id": f"t{turn}:result:{tcid}"})
                continue
        if m.get("tool_calls"):
            remaining_calls = []
            live_call_msgs = []
            for c in m["tool_calls"]:
                cid = c.get("id")
                if cid in sent_calls:
                    continue
                if cid and cid in live_calls:
                    live_call_msgs.append(
                        {
                            "id": f"t{turn}:call:{cid}",
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [c],
                        }
                    )
                else:
                    remaining_calls.append(c)
            if remaining_calls or m.get("content"):
                base = (
                    {**m, "tool_calls": remaining_calls}
                    if remaining_calls
                    else {k2: v for k2, v in m.items() if k2 != "tool_calls"}
                )
                out.append({**base, "id": f"t{turn}:{k}"})
            out.extend(live_call_msgs)
            continue
        out.append({**m, "id": f"t{turn}:{k}"})
    return out
