# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The loop for worlds that wake every assistant of a look-in at the same moment, under a deadline.

Everything runs on one event loop and the world is only touched between awaits, so no locks are
needed.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from .drivers import LookInDriver
from .seat import Call, EndOfTurn, Over, Seat

ENDED = "the conversation ended: "


async def run_episode(
    drv: LookInDriver,
    make_seat: Callable[[str], Seat],
    *,
    deadline_s: float,
    grace_s: float = 30.0,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Play one episode to its end. Returns the facts of the run that a summary needs."""
    started = time.time()
    seat_ticks: list[dict[str, Any]] = []
    checkins: list[dict[str, Any]] = []
    tick_rows: list[dict[str, Any]] = []
    ended: list[dict[str, Any]] = []
    players: dict[str, Seat] = {}
    give_up_after = drv.give_up_after_errors

    async def play_turn(player: Seat, seat: str, n: int) -> tuple[str, str]:
        player.tell(drv.begin_turn(seat))
        while drv.turn_open(seat, n):
            errors_before = player.error_answers
            try:
                move = await player.get_move()
            finally:
                # Also when a later request of the same move failed: the assistant did read those
                # error lines
                if player.error_answers > errors_before:
                    drv.log("runner_error_answer", seat, count=player.error_answers - errors_before)
            if isinstance(move, Over):
                return "failed", ENDED + move.why
            if isinstance(move, EndOfTurn):
                drv.note_end_of_turn(seat, move.reason, move.text)
                drv.end_turn(seat, move.reason, n)
                return "ok", ""
            assert isinstance(move, Call)
            if move.text:
                drv.note_said(seat, move.text, move.name)
            result = drv.call(seat, move.name, move.args, n)
            if not getattr(result, "deferred", False):
                player.tell(result.text)
            if not drv.turn_may_go_on(seat, n, result):
                break
            # The world has carried this call out; a later failure at this look-in must not undo the
            # memory of it
            player.mark()
        drv.end_turn(seat, None, n)
        return "ok", ""

    async def seat_life(
        seat: str, inbox: asyncio.Queue[tuple[int, asyncio.Queue[tuple[str, str, str]]] | None]
    ) -> None:
        dead = ""
        strikes = 0
        while True:
            item = await inbox.get()
            if item is None:
                return
            n, done = item
            outcome, why = "failed", ""
            try:
                if dead:
                    why = dead
                elif drv.skip_unsampled(seat, n):
                    outcome, why = (
                        "late",
                        "skipped: its look-in closed, or its turn at it passed, "
                        "before the assistant was free; nothing was asked",
                    )
                else:
                    if seat not in players:
                        players[seat] = make_seat(seat)
                    player = players[seat]
                    # Before the mark, so that a failed request does not lose it
                    held = drv.held_answer(seat)
                    if held:
                        player.tell(held)
                    player.mark()
                    outcome, why = await play_turn(player, seat, n)
                    strikes = 0
                    # The look-in closed while the reply was on its way: the world took nothing from
                    # it
                    if outcome == "ok" and drv.is_closed(n):
                        outcome, why = "late", "its reply came back after the look-in had closed"
                    if outcome == "failed" and why.startswith(ENDED):
                        dead = f"its conversation ended at look-in {n} ({why[len(ENDED) :][:200]})"
                        ended.append({"seat": seat, "tick": n, "why": why[:300]})
            except asyncio.CancelledError:
                outcome, why = (
                    "late",
                    "still busy when the episode ended; its request was cancelled",
                )
                raise
            except Exception as e:  # noqa: BLE001
                # One assistant's failure at one look-in is an absence, never the world's
                outcome, why = "failed", f"{type(e).__name__}: {e}"[:300]
                strikes += 1
                if seat in players:
                    players[seat].take_back()
                if not dead and give_up_after is not None and strikes >= give_up_after:
                    dead = (
                        f"its requests failed {strikes} look-ins running "
                        f"and it was given up at look-in {n}: {why[:200]}"
                    )
                    ended.append(
                        {"seat": seat, "tick": n, "why": why[:300], "after_errors_running": strikes}
                    )
            finally:
                seat_ticks.append({"seat": seat, "tick": n, "outcome": outcome, "why": why})
                done.put_nowait((seat, outcome, why))

    inboxes: dict[str, asyncio.Queue[Any]] = {}
    tasks: dict[str, asyncio.Task[None]] = {}

    def wake(seat: str, n: int, done: asyncio.Queue[tuple[str, str, str]]) -> None:
        if seat not in inboxes:
            inboxes[seat] = asyncio.Queue()
            tasks[seat] = asyncio.create_task(seat_life(seat, inboxes[seat]))
        inboxes[seat].put_nowait((n, done))

    async def wait_for(
        done: asyncio.Queue[tuple[str, str, str]], count: int
    ) -> dict[str, tuple[str, str]]:
        got: dict[str, tuple[str, str]] = {}
        end = time.time() + deadline_s
        while len(got) < count:
            left = end - time.time()
            if left <= 0:
                break
            try:
                # A timer around waiting; no request is cancelled by it
                s, outcome, why = await asyncio.wait_for(done.get(), timeout=left)
            except asyncio.TimeoutError:
                break
            got[s] = (outcome, why)
        return got

    still: list[str] = []
    try:
        for tick in drv.ticks():  # the list itself: a world may add look-ins while the episode runs
            drv.begin_tick(tick.n)
            drv.play_world_seats(tick.n)
            seats = drv.present()
            outcomes: dict[str, tuple[str, str]] = {}
            order = drv.order(tick.n)
            # One at a time: each is handed the look-in only when the one before has answered or run
            # out of its own time
            if order is not None:
                for s in order:
                    done: asyncio.Queue[tuple[str, str, str]] = asyncio.Queue()
                    wake(s, tick.n, done)
                    got = await wait_for(done, 1)
                    outcomes[s] = got.get(
                        s,
                        (
                            "late",
                            f"still busy {deadline_s:.0f}s after its turn at the look-in came",
                        ),
                    )
                    # Said at once, so that a call of its that arrives later is refused and not
                    # slipped in among the others' turns
                    if outcomes[s][0] != "ok":
                        drv.seat_absent(
                            s,
                            ("late: " if outcomes[s][0] == "late" else "failed: ") + outcomes[s][1],
                        )
            else:
                done = asyncio.Queue()
                for s in seats:
                    wake(s, tick.n, done)
                got = await wait_for(done, len(seats))
                for s in seats:
                    outcomes[s] = got.get(
                        s, ("late", f"still busy {deadline_s:.0f}s after the look-in opened")
                    )
                    if outcomes[s][0] != "ok":
                        drv.seat_absent(
                            s,
                            ("late: " if outcomes[s][0] == "late" else "failed: ") + outcomes[s][1],
                        )
            for s, (outcome, _) in outcomes.items():
                checkins.append({"seat": s, "tick": tick.n, "outcome": outcome})
            drv.after_look_in(tick.n, outcomes)
            drv.end_tick()
            n_late = sum(o == "late" for o, _ in outcomes.values())
            n_failed = sum(o == "failed" for o, _ in outcomes.values())
            row = {
                "tick": tick.n,
                "label": getattr(tick, "label", ""),
                "seats": len(outcomes),
                "ok": len(outcomes) - n_late - n_failed,
                "late": n_late,
                "failed": n_failed,
            }
            if hasattr(tick, "position"):
                row["position"] = tick.position + 1
            if hasattr(tick, "look_in"):
                row["look_in"] = tick.look_in
            if order is not None:
                row["turn_order"] = list(order)
            tick_rows.append(row)
            if progress:
                progress(
                    {
                        "look_ins_done": len(tick_rows),
                        "last": row,
                        "minutes": round((time.time() - started) / 60.0, 2),
                    }
                )

        for q in inboxes.values():  # no more look-ins
            q.put_nowait(None)
        out = drv.finish()
        if tasks:  # a short grace for replies still on their way
            _, pending = await asyncio.wait(tasks.values(), timeout=grace_s)
            still = sorted(s for s, t in tasks.items() if t in pending)
    finally:
        for t in tasks.values():
            t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    return {
        "out": out,
        "tick_rows": tick_rows,
        "seat_ticks": seat_ticks,
        "checkins": checkins,
        "conversations": {"ended_early": ended, "still_busy_when_the_grace_ran_out": still},
        # Every request failed: nothing was learned
        "no_reply_ever_came_back": not any(p.replies for p in players.values()),
        # By the look-ins' own verdicts, no assistant was ever there in time (a reply in words
        # counts as being there; a refusal or a late reply does not)
        "nobody_acted": not any(c["outcome"] == "ok" for c in checkins),
        "absences": sum(c["outcome"] != "ok" for c in checkins),
        "assistants_given_up": len(ended),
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
        "tools_handed": {s: [t["name"] for t in p.tools] for s, p in players.items()},
    }
