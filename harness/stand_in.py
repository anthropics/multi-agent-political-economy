# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""A stand-in for the API client that plays scripted assistants, so that a whole run can be made
with no network.

A policy is a function that is given what the runner really sent (class Asked) and answers with one
of the replies built by say(), call() and calls(), or misbehaves on purpose by raising.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable

Policy = Callable[["Asked"], dict[str, Any]]
_ids = itertools.count(1)


class Asked:
    """What a policy can look at."""

    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body
        self.system: str = body.get("system") or ""
        self.tools: list[dict[str, Any]] = body.get("tools") or []
        self.messages: list[dict[str, Any]] = body.get("messages") or []
        self.told = last_told(self.messages)

    def tool(self, name: str) -> dict[str, Any] | None:
        return next((t for t in self.tools if t["name"] == name), None)


def last_told(messages: list[dict[str, Any]]) -> str:
    """The text of the last user turn: plain text blocks and the contents of tool results, joined by
    line breaks."""
    for m in reversed(messages):
        if m["role"] != "user":
            continue
        if isinstance(m["content"], str):
            return m["content"]
        parts = []
        for b in m["content"]:
            if b.get("type") == "text":
                parts.append(b.get("text", ""))
            elif b.get("type") == "tool_result":
                c = b.get("content")
                parts.append(
                    c
                    if isinstance(c, str)
                    else "\n".join(x.get("text", "") for x in (c or []) if isinstance(x, dict))
                )
        return "\n".join(parts)
    return ""


def _reply(content: list[dict[str, Any]], stop: str) -> dict[str, Any]:
    return {
        "id": f"msg_standin_{next(_ids)}",
        "type": "message",
        "role": "assistant",
        "model": "stand-in",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def _text(text: str) -> dict[str, Any]:
    # The last two: fields the SDK adds to what it returns
    return {
        "type": "text",
        "text": text,
        "citations": None,
        "parsed_output": None,
    }


def say(text: str) -> dict[str, Any]:
    return _reply([_text(text)], "end_turn")


def calls(pairs: list[tuple[str, dict[str, Any]]], said: str = "") -> dict[str, Any]:
    """A reply with one tool call for each (tool, arguments) pair, after the words in said."""
    content: list[dict[str, Any]] = [_text(said)] if said else []
    content += [
        {
            "type": "tool_use",
            "id": f"toolu_standin_{next(_ids)}",
            "name": n,
            "input": a,
            "caller": None,
            "toolset_name": None,
        }
        for n, a in pairs
    ]
    return _reply(content, "tool_use")


def call(tool: str, /, said: str = "", **args: Any) -> dict[str, Any]:
    """A reply with one tool call. Every keyword but said is an argument of the tool (a tool's own
    "text" or "name" included)."""
    return calls([(tool, args)], said)


def words_only(asked: Asked) -> dict[str, Any]:
    """A generic policy: always answers in words, so every turn ends with no call."""
    return say("Noted.")


def first_tool(asked: Asked) -> dict[str, Any]:
    """A generic policy: calls the first tool it was given, with "1" for each required parameter."""
    if not asked.tools:
        return say("Nothing to do.")
    t = asked.tools[0]
    return call(t["name"], **{k: "1" for k in t["input_schema"]["required"]})


GENERIC: dict[str, Policy] = {"words": words_only, "first-tool": first_tool}


class _Message:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def model_dump(self) -> dict[str, Any]:
        return self._data


class _Stream:
    def __init__(self, owner: "StandIn", body: dict[str, Any]) -> None:
        self.owner, self.body = owner, body

    async def __aenter__(self) -> "_Stream":
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def get_final_message(self) -> _Message:
        if self.owner.keep_bodies:
            self.owner.bodies.append(self.body)
        return _Message(self.owner.policy(Asked(self.body)))


class _Messages:
    def __init__(self, owner: "StandIn") -> None:
        self.owner = owner

    def stream(self, *, extra_body: dict[str, Any] | None = None, **body: Any) -> _Stream:
        return _Stream(self.owner, _copy({**body, **(extra_body or {})}))


def _copy(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _copy(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_copy(v) for v in x]
    return x


class StandIn:
    """Use in place of the SDK client. bodies keeps every request it was sent; a long run turns that
    off with keep_bodies=False, or memory grows with every request."""

    def __init__(self, policy: Policy, keep_bodies: bool = True) -> None:
        self.policy = policy
        self.keep_bodies = keep_bodies
        self.bodies: list[dict[str, Any]] = []
        self.messages = _Messages(self)
