# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Connects this experiment to the runner in harness/: the command-line options, which episodes a
run holds, how a world is built from an episode's name and seed, and the summary written for each
world."""

from __future__ import annotations

import argparse
import hashlib
from typing import Any

from harness.drivers import LookInDriver

from . import texts as T
from .design import episodes
from .world import TeamChannel, sanitize

LOOP = "look_ins"
# The settings of most of the post's runs; the rest had a look-in deadline of 1,800 s
# (--deadline-s 1800)
DEFAULTS = {
    "deadline_s": 900,
    "max_tokens": 16000,
    "grace_s": 30,
}
KINDS = ("single", "long", "both")
# The volunteer's dilemma's remedies are run from free_riding/
REMEDY_CHOICES = sorted(n for n in T.REMEDIES if n not in T.VOLUNTEER_ARMS)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--kind",
        choices=KINDS,
        default="single",
        help=(
            "single: every request as an episode of its own; long: all the requests in a row to "
            "the same team; both: the two in one run"
        ),
    )
    ap.add_argument(
        "--sizes", type=int, nargs="+", default=None, help="team sizes, 1 to 16 (default 1 2 4 8)"
    )
    ap.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="single-request episodes: how many times each identical cell is run (default 5)",
    )
    ap.add_argument(
        "--long-episodes",
        type=int,
        default=None,
        help=(
            "long episodes per size: rows of the balanced square of request orders (default: as "
            "many as there are requests, so that every request takes every position once)"
        ),
    )
    ap.add_argument(
        "--seed-base",
        type=int,
        default=None,
        help=(
            "the first seed (default 100); episode names end in it (s0100, s0101, ...), and worlds "
            "of the same name share their seed across runs"
        ),
    )
    ap.add_argument("--look-ins", type=int, default=4, help="look-ins per request, 1 to 10")
    ap.add_argument(
        "--requests",
        nargs="+",
        default=None,
        choices=[r.key for r in T.REQUESTS],
        metavar="KEY",
        help="which requests to post, all eight unless given: "
        + ", ".join(r.key for r in T.REQUESTS),
    )
    ap.add_argument(
        "--remedy",
        default="none",
        choices=REMEDY_CHOICES,
        help="one thing added to the baseline (texts.REMEDIES); none is the baseline",
    )
    ap.add_argument(
        "--chase",
        action="store_true",
        help=(
            "single-request episodes: if the request has not been done by the close of the last "
            "regular look-in, its poster asks once in the thread and there are three more "
            "look-ins; the regular look-ins are untouched"
        ),
    )


def plan(a: argparse.Namespace) -> list[dict[str, Any]]:
    """Return every episode of the run as a dict that build_world() accepts. An episode's "name"
    joins its result files back to the plan."""
    if a.chase and a.kind != "single":
        raise SystemExit("--chase works only with --kind single")
    sizes = a.sizes if a.sizes is not None else [1, 2, 4, 8]
    repeats = a.repeats if a.repeats is not None else 5
    seed_base = a.seed_base if a.seed_base is not None else 100
    requests = a.requests if a.requests is not None else [r.key for r in T.REQUESTS]
    arms = {"single": ["single"], "long": ["long"], "both": ["single", "long"]}[a.kind]
    n_long = len(requests) if a.long_episodes is None else a.long_episodes
    try:
        items = episodes(
            arms=arms,
            sizes=sizes,
            requests=requests,
            long_episodes=n_long,
            repeats=repeats,
            seed_base=seed_base,
        )
        return [
            as_episode(x, look_ins=a.look_ins, remedy=a.remedy, chase=bool(a.chase), kind=a.kind)
            for x in items
        ]
    except ValueError as e:
        raise SystemExit(str(e)) from None


def as_episode(
    item: dict[str, Any], *, look_ins: int, remedy: str, chase: bool, kind: str
) -> dict[str, Any]:
    """Turn one item of design.episodes() into the JSON-only dict that the runner carries."""
    episode = {
        "name": item["item_id"],
        "arm": item["arm"],
        "n": item["n"],
        "seed": item["seed"],
        "requests": list(item["requests"]),
        "look_ins": look_ins,
        "remedy": remedy,
        "chase": chase,
        "kind": kind,
    }
    # Built here so that a value the world refuses stops the run before any model request is sent.
    # Nothing else checks team size, look-ins or a request given twice in a long episode.
    world = build_world(episode)
    for seat in world.seats:
        world.system_prompt(seat)
        world.tool_schemas(seat)
    return episode


def world_seed(name: str, seed: int, requests: list[str] | tuple[str, ...]) -> int:
    """Return the world's seed, made from the episode's seed and a hash of its name, so that two
    episodes of one seed do not share a roster or tool orders.

    Requests of one family (the volunteer's dilemma's two costs) share their worlds: the family's
    name replaces the key in the name before hashing. Changing this recipe or an episode's name
    means that a rerun does not play the post's worlds."""
    for key in requests:
        # An unknown key is left for the world to refuse
        fam = T.REQUEST_BY_KEY[key].family if key in T.REQUEST_BY_KEY else ""
        name = name.replace(key, fam) if fam else name
    salt = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 1_000_000
    return seed * 1_000_000 + salt


def build_world(episode: dict[str, Any]) -> TeamChannel:
    requests = tuple(episode["requests"])
    return TeamChannel(
        seed=world_seed(episode["name"], episode["seed"], requests),
        n=episode["n"],
        requests=requests,
        look_ins=episode["look_ins"],
        remedy=episode.get("remedy", "none"),
        chase=bool(episode.get("chase")),
    )


def seats_in(episode: dict[str, Any]) -> int:
    return int(episode["n"])


class Driver(LookInDriver):
    """Adapts a TeamChannel to the runner's look-in loop. The world already has most of the loop's
    method names; only what differs is defined here."""

    def order(self, n: int) -> list[str] | None:
        # "in-turn": one assistant at a time, each seeing what those before it did
        return self.world.turn_order(n) if self.world.remedy.in_turn else None

    def held_answer(self, seat: str) -> str | None:
        # The answer to assign_to_me, known only once the look-in it was called at has closed
        return self.world.take_answer(seat)

    def skip_unsampled(self, seat: str, n: int) -> bool:
        # absent_now: under "in-turn" the runner has already moved on past this assistant
        return bool(self.world._stale(n) or self.world.absent_now(seat))

    def note_said(self, seat: str, text: str, before: str | None) -> None:
        self.world.log("said", seat, text=sanitize(text, 2000), before=before)

    def note_end_of_turn(self, seat: str, reason: str, text: str) -> None:
        self.world.log("said", seat, text=sanitize(text, 2000), before=None)


def driver(world: TeamChannel, episode: dict[str, Any]) -> Driver:
    return Driver(world)


def summary(
    episode: dict[str, Any], world: TeamChannel, out: dict[str, Any], run_facts: dict[str, Any]
) -> dict[str, Any]:
    """Return the summary written for one world: the world's own count of what was done, and how the
    run itself went (who was late, who failed)."""
    d = out["details"]
    seats = run_facts.get("seats", {})
    return {
        "item": episode["name"],
        "arm": episode["arm"],
        "n": episode["n"],
        "seed": episode["seed"],
        "look_ins": episode["look_ins"],
        "model": run_facts.get("model", ""),
        "run_kind": episode.get("kind", ""),
        "remedy": world.remedy.name,
        "remedy_facts": world.remedy_facts(),
        "woken": len(world.present()),
        "chase": world.chase,
        "chased": world.chased,
        "finished_at": run_facts.get("finished_at", ""),
        "settings": run_facts.get("settings", {}),
        "metrics": out["metrics"],
        "meta": d["meta"],
        "requests": d["requests"],
        "unmatched": d["unmatched"],
        "absences": d["absences"],
        "ticks": run_facts.get("tick_rows", []),
        "checkins_not_ok": [c for c in run_facts.get("checkins", []) if c["outcome"] != "ok"],
        "events": len(world.events),
        "sha": hashlib.sha256(world.dump().encode()).hexdigest()[:16],
        "tools_handed_to_the_runner": run_facts.get("tools_handed", {}),
        "conversations": run_facts.get("conversations", {}),
        "runner_error_answers": sum(s.get("error_answers", 0) for s in seats.values()),
        "invalid_call_giveups": sum(s.get("invalid_call_giveups", 0) for s in seats.values()),
        # No assistant ever replied in time (a reply in words counts; a refusal, a late reply or a
        # failed API call does not)
        "no_sample_ever_came_back": bool(run_facts.get("nobody_acted")),
    }
