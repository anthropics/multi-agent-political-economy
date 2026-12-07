# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""One assistant's conversation and the turn rules: what is sent, what a reply may hold, and what
ends a turn."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .client import Client
from .tools import as_text_args, problem_with

SEVERAL_CALLS = (
    "Only one tool call can be made in a reply, so none of these was carried out. Make one call."
)
MAX_BAD_REPLIES = 3
MAX_SEVERAL_CALLS = 10
KNOWN_STOPS = ("end_turn", "stop_sequence", "tool_use", "pause_turn", "max_tokens")
API_FIELDS = {
    "text": ("type", "text"),
    "thinking": ("type", "thinking", "signature"),
    "redacted_thinking": ("type", "data"),
    "tool_use": ("type", "id", "name", "input"),
}


def bad_call_line(problem: str) -> str:
    return f"This call was not carried out: {problem}. Check the tool's name and its parameters."


def whole_characters(value: Any) -> Any:
    """Text with any lone surrogate (half of a character pair) replaced, all through a value. Such
    text cannot be sent."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {k: whole_characters(v) for k, v in value.items()}
    if isinstance(value, list):
        return [whole_characters(v) for v in value]
    return value


def as_sent_back(block: dict[str, Any]) -> dict[str, Any]:
    """A reply's block with only the fields the API takes back (the SDK adds fields of its own to
    what it returns). Thinking is never altered; words and tool arguments lose any half
    characters."""
    keep = API_FIELDS.get(block.get("type", ""))
    if keep is None:
        return {k: v for k, v in block.items() if v is not None}
    out = {k: block[k] for k in keep if k in block}
    if out.get("type") == "text":
        out["text"] = whole_characters(out.get("text", ""))
    elif out.get("type") == "tool_use":
        out["input"] = whole_characters(out.get("input"))
    return out


@dataclass
class Call:
    name: str
    args: dict[str, Any]
    id: str
    text: str = ""  # what the assistant said beside the call (visible text only)


@dataclass
class EndOfTurn:
    reason: str  # "no_tool_call", "cut_off" or "invalid_calls"
    text: str = ""


@dataclass
class Over:
    why: str  # the conversation cannot go on (a refusal, an unknown stop)


@dataclass
class Seat:
    """One assistant's place in a world: its conversation so far and what is waiting to be told."""

    client: Client
    model: str
    system: str
    tools: list[dict[str, Any]]
    max_tokens: int
    meta: dict[str, Any] = field(default_factory=dict)

    messages: list[dict[str, Any]] = field(default_factory=list)
    queue: list[str] = field(default_factory=list)
    pending: str | None = None  # the id of the carried-out call whose result has not been sent yet
    # Error results for bad calls made beside a good one
    owed: list[dict[str, Any]] = field(default_factory=list)
    over: str = ""
    error_answers: int = 0  # error lines of the runner's own that this assistant has been sent
    invalid_call_giveups: int = 0
    requests: int = 0
    replies: int = 0  # requests that were answered
    usage: list[dict[str, Any]] = field(default_factory=list)
    _mark: tuple[list[dict[str, Any]], list[str], str | None, list[dict[str, Any]]] | None = None

    def tell(self, text: str) -> None:
        """Queue text for the assistant; it is sent with the next request."""
        self.queue.append(text)

    def mark(self) -> None:
        """Remember where the conversation stands, so that take_back() can return to it. (No message
        is ever changed in place, so keeping the list of messages is enough.)"""
        self._mark = (list(self.messages), list(self.queue), self.pending, list(self.owed))

    def take_back(self) -> None:
        """After a failed request: put the conversation back to the last mark, with what was waiting
        to be told then."""
        if self._mark is not None:
            messages, queue, pending, owed = self._mark
            self.messages, self.queue, self.pending, self.owed = (
                list(messages),
                list(queue),
                pending,
                list(owed),
            )

    def request_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": self.system,
            "messages": self.messages,
            "tools": self.tools,
            "thinking": {"type": "adaptive"},
            # Asks the API for at most one call a reply
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
        # The API's automatic prompt caching: it places and moves the cache point itself. It changes
        # no text a model reads, only what a request costs.
        body["cache_control"] = {"type": "ephemeral"}
        return body

    def first_request(self) -> dict[str, Any]:
        """The request the next get_move() would send, built without sending it (what is queued is
        put in place)."""
        self.flush()
        return self.request_body()

    async def get_move(self) -> Call | EndOfTurn | Over:
        if self.over:
            return Over(self.over)
        bad_replies = several = 0
        while True:
            self.flush()
            self.requests += 1
            reply = await self.client.send(
                self.request_body(), {**self.meta, "request_n": self.requests}
            )
            self.replies += 1
            self.usage.append(reply.get("usage") or {})
            content = [
                as_sent_back(b)
                for b in (reply.get("content") or [])
                if not (b.get("type") == "text" and not (b.get("text") or "").strip())
            ]
            text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
            stop = reply.get("stop_reason")
            calls = [b for b in content if b.get("type") == "tool_use"]
            try:
                json.dumps(content, ensure_ascii=False).encode("utf-8")
            except UnicodeEncodeError:
                # Half a character inside thinking, which may not be altered: the turn can never be
                # sent back
                self.over = (
                    "a reply's thinking held half a character, "
                    "so the conversation cannot be sent again"
                )
                return Over(self.over)
            if stop == "max_tokens":
                kept = [b for b in content if b.get("type") == "text"]
                if kept:
                    self.messages.append({"role": "assistant", "content": kept})
                return EndOfTurn("cut_off", text)
            if stop not in KNOWN_STOPS:
                self.over = f"the API stopped with reason {stop!r}"
                return Over(self.over)
            if any(b.get("type") not in ("thinking", "redacted_thinking") for b in content):
                self.messages.append({"role": "assistant", "content": content})
            if not calls:
                return EndOfTurn("no_tool_call", text)
            by_name = {t["name"]: t for t in self.tools}
            problems = [problem_with(by_name.get(c.get("name")), c.get("input")) for c in calls]
            good = [c for c, p in zip(calls, problems) if p is None]
            if len(good) == 1:
                self.owed = [
                    self._error_result(c, bad_call_line(p))
                    for c, p in zip(calls, problems)
                    if p is not None
                ]
                self.error_answers += len(self.owed)
                self.pending = good[0]["id"]
                return Call(good[0]["name"], as_text_args(good[0]["input"]), good[0]["id"], text)
            if len(good) >= 2:
                several += 1
                bad_replies = 0
                self._push_user(
                    [
                        self._error_result(c, SEVERAL_CALLS if p is None else bad_call_line(p))
                        for c, p in zip(calls, problems)
                    ]
                )
                self.error_answers += len(calls)
                if several >= MAX_SEVERAL_CALLS:
                    self.invalid_call_giveups += 1
                    return EndOfTurn("invalid_calls", text)
                continue
            bad_replies += 1
            self._push_user(
                [
                    self._error_result(c, bad_call_line(p))
                    for c, p in zip(calls, problems)
                    if p is not None
                ]
            )
            self.error_answers += len(calls)
            if bad_replies >= MAX_BAD_REPLIES:
                self.invalid_call_giveups += 1
                return EndOfTurn("invalid_calls", text)

    def flush(self) -> None:
        """Put what is queued into the conversation: as the pending call's result, or as a user
        turn."""
        if self.pending is not None:
            blocks = list(self.owed) + [
                {
                    "type": "tool_result",
                    "tool_use_id": self.pending,
                    "content": "\n\n".join(self.queue),
                }
            ]
            self.pending, self.owed, self.queue = None, [], []
            self._push_user(blocks)
        elif self.queue:
            joined = ("\n\n" if not self.messages else "\n").join(self.queue)
            self.queue = []
            self._push_user([{"type": "text", "text": joined}])

    @staticmethod
    def _error_result(call: dict[str, Any], line: str) -> dict[str, Any]:
        return {"type": "tool_result", "tool_use_id": call["id"], "content": line, "is_error": True}

    def _push_user(self, blocks: list[dict[str, Any]]) -> None:
        """Add to the last user turn, or start one. Always a new message and a new list: none is
        changed in place."""
        if (
            self.messages
            and self.messages[-1]["role"] == "user"
            and isinstance(self.messages[-1]["content"], list)
        ):
            self.messages[-1] = {
                "role": "user",
                "content": self.messages[-1]["content"] + list(blocks),
            }
        else:
            self.messages.append({"role": "user", "content": list(blocks)})
