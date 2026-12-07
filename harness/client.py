# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The one place that calls the API: caps calls in flight, retries, and writes every attempt as a
JSON line."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from typing import Any

RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504, 529)
# The first wait before trying again; it doubles each time, to at most a minute, before a random
# factor of 0.5 to 1.5
BACKOFF_S = 2.0


def as_json(obj: Any) -> str:
    """JSON that never fails on a lone surrogate (half of a character pair) in a reply."""
    return (
        json.dumps(obj, ensure_ascii=False, default=str)
        .encode("utf-8", "surrogatepass")
        .decode("utf-8", "replace")
    )


class StreamEndedEarly(Exception):
    """The reply's stream closed before the reply said why it stopped."""


def worth_another_try(e: BaseException) -> bool:
    """Errors worth another try: a lost connection, a time-out, a reply whose stream broke off, or a
    busy or failing server. The SDK retries these until a reply begins to stream. The loop in send()
    retries them after that, and also when the SDK has given up, so one request can be tried
    (max_retries + 1) x (stream_retries + 1) times."""
    status = getattr(e, "status_code", None)
    if status in RETRY_STATUS:
        return True
    if isinstance(status, int) and 400 <= status < 500:
        return False  # the request itself was refused; asking again will not help
    # AssertionError: the SDK asserts when a stream closes before its first event
    if type(e).__name__ in (
        "StreamEndedEarly",
        "AssertionError",
        "APIConnectionError",
        "APITimeoutError",
        "ReadTimeout",
        "ReadError",
        "RemoteProtocolError",
        "ConnectError",
    ):
        return True
    body = getattr(e, "body", None)
    kind = ((body.get("error") or {}).get("type") if isinstance(body, dict) else "") or ""
    words = (str(e) + " " + kind).lower()
    # The last: the SDK's error for a tool call whose arguments are not valid JSON; the reply is
    # sampled again
    return any(
        w in words
        for w in (
            "overloaded",
            "rate_limit",
            "rate limit",
            "api_error",
            "timeout_error",
            "unable to parse tool parameter",
        )
    )


class Client:
    """Wraps an SDK client (or anything with the same messages.stream interface, such as the
    stand-in).

    send(request, meta) returns the reply as a plain dict. An error that is worth another try (see
    worth_another_try) is retried stream_retries times at most, with a growing wait; a request that
    still fails raises to the caller. Every attempt made here is one line in requests.jsonl, which
    is only ever added to; the SDK's own retries do not show there.

    A line holds only the messages added since the same assistant's last line, and the system text
    and tools only on an assistant's first line. To rebuild what was sent, keep a list for each run,
    episode and assistant, and on each line set it to list[:messages_kept] + messages_added. A line
    whose request says "as in attempt 1" adds nothing. Skip a line that does not parse: a run killed
    in mid-write leaves one.
    """

    def __init__(
        self,
        sdk: Any = None,
        *,
        out_dir: str | None = None,
        max_in_flight: int = 32,
        max_retries: int = 8,
        timeout_s: float = 1800.0,
        extra_body: dict[str, Any] | None = None,
        stream_retries: int = 3,
    ) -> None:
        if sdk is None:
            import anthropic  # the public SDK; reads ANTHROPIC_API_KEY

            sdk = anthropic.AsyncAnthropic(max_retries=max_retries, timeout=timeout_s)
        self.sdk = sdk
        # Settings the SDK does not name, passed through its own extra_body argument
        self.extra_body = dict(extra_body or {})
        self.max_in_flight = max(1, max_in_flight)
        self.stream_retries = max(0, stream_retries)
        self._slots: asyncio.Semaphore | None = None
        self._log_path = os.path.join(out_dir, "requests.jsonl") if out_dir else None
        # On every line, so that a replayed episode's lines can be told apart
        self.run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{os.getpid()}"
        if self._log_path and os.path.exists(self._log_path):
            # A run that was killed in mid-write leaves a fragment: start on a new line
            with open(self._log_path, "rb+") as f:
                f.seek(0, os.SEEK_END)
                if f.tell():
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        f.write(b"\n")
        self._logged: dict[tuple[Any, Any], list[Any]] = {}
        self.requests = 0
        self.failures = 0
        self.first_error = ""

    def _record(self, row: dict[str, Any]) -> None:
        if self._log_path:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(as_json(row) + "\n")

    def forget(self, episode: Any) -> None:
        """An episode has ended: let go of its conversations (kept only to know what is new on each
        log line)."""
        for key in [k for k in self._logged if k[0] == episode]:
            del self._logged[key]

    def _what_is_new(self, body: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
        key = (meta.get("episode"), meta.get("seat"))
        before = self._logged.get(key)
        messages = body.get("messages") or []
        kept = 0
        if before is not None:
            while kept < len(before) and kept < len(messages) and before[kept] is messages[kept]:
                kept += 1
        self._logged[key] = list(messages)
        shown = {k: v for k, v in body.items() if k not in ("messages", "system", "tools")}
        if before is None:
            shown["system"], shown["tools"] = body.get("system"), body.get("tools")
        shown.update(messages_kept=kept, messages_added=messages[kept:])
        if self.extra_body:
            shown["extra_body"] = self.extra_body
        return shown

    async def send(
        self, request: dict[str, Any], meta: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if self._slots is None:
            self._slots = asyncio.Semaphore(self.max_in_flight)
        meta = dict(meta or {})
        shown = self._what_is_new(request, meta)
        kwargs = dict(request)
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        self.requests += 1
        attempt = 0
        while True:
            attempt += 1
            t0 = time.time()
            row: dict[str, Any] = {
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                "run": self.run_id,
                **meta,
                "attempt": attempt,
                "request": shown if attempt == 1 else "as in attempt 1",
            }
            try:
                async with self._slots:
                    async with self.sdk.messages.stream(**kwargs) as stream:
                        message = await stream.get_final_message()
                reply = message.model_dump()
                if reply.get("stop_reason") is None:
                    raise StreamEndedEarly("the reply's stream ended before the reply did")
            except asyncio.CancelledError:
                row.update(error="cancelled", seconds=round(time.time() - t0, 2))
                self._record(row)
                raise
            except Exception as e:  # noqa: BLE001
                # Recorded; retried if it is worth it; else raised to the loop, which decides what a
                # failure costs
                again = attempt <= self.stream_retries and worth_another_try(e)
                row.update(
                    error=f"{type(e).__name__}: {e}"[:2000],
                    seconds=round(time.time() - t0, 2),
                    will_try_again=again,
                )
                self._record(row)
                if again:
                    await asyncio.sleep(
                        min(60.0, BACKOFF_S * 2.0 ** (attempt - 1)) * (0.5 + random.random())
                    )
                    continue
                self.failures += 1
                self.first_error = self.first_error or row["error"][:300]
                raise
            usage = reply.get("usage") or {}
            # Tokens written to and read from the prompt cache
            row.update(
                reply=reply,
                seconds=round(time.time() - t0, 2),
                cache={
                    "written": usage.get("cache_creation_input_tokens"),
                    "read": usage.get("cache_read_input_tokens"),
                },
            )
            self._record(row)
            return reply
