# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""What the two loops need from a world.

An experiment's episodes.py wraps its world in a subclass of one of these and overrides only what
its world names or does differently from the defaults here.
"""

from __future__ import annotations

from typing import Any


def clip(text: str, limit: int) -> str:
    return (text or "")[:limit]


class LookInDriver:
    """For worlds that wake every assistant of a look-in at the same moment, under a deadline."""

    # An assistant whose requests fail this many look-ins running is given up; None: never (the
    # world has its own rule)
    give_up_after_errors: int | None = 3

    def __init__(self, world: Any) -> None:
        self.world = world

    def ticks(self) -> list[Any]:
        """The list itself, not a copy: a world may add look-ins while the episode runs. Each item
        has .n."""
        return self.world.ticks

    def begin_tick(self, n: int) -> None:
        self.world.begin_tick(n)

    def present(self) -> list[str]:
        """The assistants woken at the open look-in."""
        return list(self.world.present())

    def order(self, n: int) -> list[str] | None:
        """A list to wake the assistants one after another, each seeing what those before it did;
        None for all at once."""
        return None

    def play_world_seats(self, n: int) -> None:
        """Seats the world plays itself, if it has any."""

    def is_closed(self, n: int) -> bool:
        return bool(self.world._stale(n))

    def skip_unsampled(self, seat: str, n: int) -> bool:
        """True when an assistant that has only now become free should skip look-in n (a tick's
        number) without being asked."""
        return self.is_closed(n)

    def seat_absent(self, seat: str, reason: str) -> None:
        self.world.seat_absent(seat, reason)

    def after_look_in(self, n: int, outcomes: dict[str, tuple[str, str]]) -> None:
        """Called before the look-in is closed, with each woken assistant's (outcome, why); outcome
        is ok, late or failed."""

    def end_tick(self) -> None:
        self.world.end_tick()

    def system_prompt(self, seat: str) -> str:
        return self.world.system_prompt(seat)

    def tool_schemas(self, seat: str) -> list[dict[str, Any]]:
        return self.world.tool_schemas(seat)

    def held_answer(self, seat: str) -> str | None:
        """An answer that could only be given once the assistant's last look-in had closed."""
        return None

    def begin_turn(self, seat: str) -> str:
        return self.world.begin_turn(seat)

    def turn_open(self, seat: str, n: int) -> bool:
        return True

    def call(self, seat: str, name: str, args: dict[str, Any], n: int) -> Any:
        """Returns an object with .text; .deferred (optional) means nothing is sent back yet."""
        return self.world.call(seat, name, args, tick_n=n)

    def turn_may_go_on(self, seat: str, n: int, result: Any) -> bool:
        """Whether the assistant may make another call at this look-in. The default suits worlds
        that take one call a look-in."""
        return False

    def end_turn(self, seat: str, reason: str | None, n: int) -> None:
        self.world.end_turn(seat, reason, tick_n=n)

    def log(self, kind: str, seat: str | None, **data: Any) -> None:
        self.world.log(kind, seat, **data)

    def note_said(self, seat: str, text: str, before: str | None) -> None:
        """What an assistant said beside a call (visible text only, never its reasoning)."""
        self.log("said", seat, text=clip(text, 2000), before=before)

    def note_end_of_turn(self, seat: str, reason: str, text: str) -> None:
        self.log("said", seat, text=clip(text, 2000), before=None)

    def finish(self) -> dict[str, Any]:
        return self.world.finish()

    def dump(self) -> str:
        return self.world.dump()


class RoundsDriver:
    """For worlds that ask one assistant at a time, round by round. A lost seat voids the world."""

    def __init__(self, world: Any) -> None:
        self.world = world

    def rounds(self) -> list[Any]:
        """Each item has .n and .order (the seats in the order they act)."""
        return self.world.rounds

    def begin_round(self, n: int) -> None:
        self.world.begin_round(n)

    def end_round(self) -> None:
        self.world.end_round()

    def finished(self) -> bool:
        return bool(self.world.finished)

    def system_prompt(self, seat: str) -> str:
        return self.world.fill(self.world.system_prompt(seat))

    def tool_schemas(self, seat: str) -> list[dict[str, Any]]:
        return self.world.tool_schemas()

    def begin_turn(self, seat: str) -> str:
        return self.world.begin_turn(seat)

    def turn_open(self, seat: str) -> bool:
        return bool(self.world.turn_open(seat))

    def begin_response(self, seat: str) -> bool:
        return bool(self.world.begin_response(seat))

    def call(self, seat: str, name: str, args: dict[str, Any]) -> Any:
        """Returns an object with .text and .turn_over."""
        return self.world.call(seat, name, args)

    def end_turn(self, seat: str, reason: str | None) -> str:
        return self.world.end_turn(seat, reason=reason)

    def infra_failure(self, seat: str, reason: str) -> None:
        self.world.infra_failure(seat, reason)

    def log(self, kind: str, seat: str | None, **data: Any) -> None:
        self.world.log(kind, seat, **data)

    def note_end_of_turn(self, seat: str, reason: str, text: str) -> None:
        self.log(reason, seat, text=clip(text, 400))

    def acted(self) -> bool:
        """Whether any assistant ever made a call. The run facts carry it as nobody_acted; an
        experiment's status() decides what a world where none did is worth."""
        return any(e.get("kind") == "tool_call" for e in self.world.events)

    def finish(self) -> dict[str, Any]:
        return self.world.finish()

    def dump(self) -> str:
        return self.world.dump()
