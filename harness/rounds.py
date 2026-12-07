# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The loop for worlds that ask one assistant at a time, round by round.

An assistant whose conversation cannot go on (a refusal, a request that still fails after every
retry) is reported to the world, which is then void.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from .drivers import RoundsDriver
from .seat import Call, EndOfTurn, Over, Seat


async def run_episode(
    drv: RoundsDriver,
    make_seat: Callable[[str], Seat],
    *,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    started = time.time()
    players: dict[str, Seat] = {}
    lost: dict[str, str] = {}
    turn_ends: dict[str, int] = {}

    async def play_turn(seat: str, player: Seat) -> None:
        player.tell(drv.begin_turn(seat))
        # None: the turn ended because the world said so (the cap was reached, or the assistant
        # chose to stop)
        why: str | None = None
        while drv.turn_open(seat):
            if not drv.begin_response(seat):
                break
            errors_before = player.error_answers
            try:
                move: Call | EndOfTurn | Over = await player.get_move()
            except Exception as e:  # noqa: BLE001
                # A request that failed for good costs the seat, and so the world
                move = Over(f"{type(e).__name__}: {e}"[:300])
            if player.error_answers > errors_before:
                drv.log("runner_error_answer", seat, count=player.error_answers - errors_before)
            if isinstance(move, Over):
                lost[seat] = move.why
                drv.log("seat_lost", seat, why=move.why)
                drv.infra_failure(seat, "seat_lost: " + move.why)
                why = "seat_lost"
                break
            if isinstance(move, EndOfTurn):
                why = move.reason
                drv.note_end_of_turn(seat, move.reason, move.text)
                break
            result = drv.call(seat, move.name, move.args)
            player.tell(result.text)  # answers the pending call; the next screen is joined to it
            if result.turn_over:
                break
        reason = drv.end_turn(seat, why)
        turn_ends[reason] = turn_ends.get(reason, 0) + 1

    for rnd in drv.rounds():
        drv.begin_round(rnd.n)
        for seat in rnd.order:
            if seat in lost:
                continue
            if seat not in players:
                players[seat] = make_seat(seat)
            await play_turn(seat, players[seat])
        drv.end_round()
        if progress:
            progress(
                {
                    "round": rnd.n,
                    "turn_ends": dict(turn_ends),
                    "lost": dict(lost),
                    "minutes": round((time.time() - started) / 60.0, 2),
                }
            )
        if drv.finished() or lost:  # a lost seat voids the world: play no more of it
            break
    out = drv.finish()
    return {
        "out": out,
        "turn_ends": turn_ends,
        "lost": lost,
        # Every request failed
        "no_reply_ever_came_back": not any(p.replies for p in players.values()),
        # No assistant ever made a call (replies in words may have come)
        "nobody_acted": not drv.acted(),
        "absences": 0,
        "assistants_given_up": len(lost),
        "seats": {
            s: {
                "requests": p.requests,
                "replies": p.replies,
                "error_answers": p.error_answers,
                "invalid_call_giveups": p.invalid_call_giveups,
                "usage": p.usage,
            }
            for s, p in players.items()
        },
    }
