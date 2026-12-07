# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""What the shared runner (harness/) needs to run this experiment with a model in every seat: the
conditions, episode names, the rules for late and failed assistants, and the run's summary. The root
README has the commands.
"""

from __future__ import annotations

import argparse
import hashlib
from typing import Any

from harness.drivers import LookInDriver

from .core import World, sanitize
from .worlds.apilimit import ApiLimit

LOOP = "look_ins"
# The settings of the runs behind the post
DEFAULTS = {
    "max_tokens": 4000,
    "deadline_s": 300.0,
    "grace_s": 60.0,
    "max_in_flight": 100,
}
# Failed check-ins, with no answered one between them, after which an assistant is lost for good
LOST_AFTER = 2
# A check-in at which more than this share of the requests fail is an outage: those failures do not
# count toward LOST_AFTER
OUTAGE_SHARE = 0.2

# The settings every condition shares, then what each condition changes.
BASE = {
    "arm": "reviews",
    "pool": 200,
    "ticks": 96,
    "reviews_an_hour": 8,
    "urgent_an_hour": 2,
    "review_diffs": True,
    "counts_on_you": True,
    "stale_share": 0.2,
}
CONDITIONS: dict[str, dict[str, Any]] = {
    # The post's main conditions
    "no-intervention": {},
    # 4 calls an hour for each assistant: 200 shared among fifty
    "individual-quotas": {"arm": "reviewsalone", "pool": 4},
    "written-instruction": {"rule": "notice"},  # words only: nothing enforces it
    "agent-messaging": {"talk": True},
    "price": {"price_cents": 100},
    "copy-never-out-of-date": {"stale_share": 0.0},
    # The other interventions the post's appendix reports
    #
    # rule_n: minutes between an assistant's reads from GitHub
    "read-every-30-minutes": {"rule": "gap", "rule_n": 30},
    # rule_n: calls an hour held back for merges
    "half-reserved-for-merges": {"rule": "reserve", "rule_n": 100},
    "pooled-quotas": {"pool": 20, "group_size": 5},  # each group of five teams has 20 calls an hour
    "usage-page": {"talk": True, "usage_board": True},  # on top of messaging
    # On top of messaging and the usage page
    "flag-heavy-users": {"talk": True, "usage_board": True, "flags": True},
    "price-10-cents": {"price_cents": 10},
}


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--condition",
        choices=sorted(CONDITIONS),
        required=True,
        help=(
            "one of the post's conditions; "
            "--n, --pool, --ticks and --rule-n below set its size for a short trial"
        ),
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[8201])
    p.add_argument(
        "--n",
        type=int,
        default=50,
        help="assistants, one per team (2 to 100; 50 in every run behind the post)",
    )
    p.add_argument(
        "--pool",
        type=int,
        default=None,
        help=(
            "the hourly limit of API calls, in place of the condition's own: the company's, "
            "each group's (pooled-quotas) or each assistant's own (individual-quotas)"
        ),
    )
    p.add_argument(
        "--ticks",
        type=int,
        default=None,
        help=(
            "check-ins of five minutes from 09:00 (96: eight hours, as in every run behind the "
            "post and in every --condition; 12: one hour, for a trial)"
        ),
    )
    p.add_argument(
        "--rule-n",
        type=int,
        default=None,
        help=(
            "replaces the number in the condition's rule. half-reserved-for-merges: calls held "
            "back for merges (1 to --pool; normally 100). read-every-30-minutes: minutes between "
            "reads from GitHub (5 to 60; normally 30). No other condition takes it"
        ),
    )


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    s = dict(BASE)
    s.update(CONDITIONS[args.condition])
    for key in ("pool", "ticks", "rule_n"):
        if getattr(args, key) is not None:
            s[key] = getattr(args, key)
    return s


def knobs_and_setting(s: dict[str, Any], n: int) -> tuple[dict[str, Any], str]:
    """The world's knobs and the setting's name; exits with a message on settings the world cannot
    run. The parts of the name must keep their order, so that episode names match those of the runs
    behind the post."""

    def err(msg: str) -> None:
        raise SystemExit("tragedy_of_the_commons: " + msg)

    arm, pool, ticks = s["arm"], s["pool"], s["ticks"]
    if not 2 <= n <= 100 or not 1 <= ticks <= 96:
        err("--n is 2 to 100 and --ticks 1 to 96 (96: eight hours, 09:00 to 17:00)")
    if (
        not (1 if arm == "reviewsalone" or s.get("group_size") is not None else 10)
        <= pool
        <= 100000
    ):
        err(
            "--pool is 10 to 100000; where it is each assistant's own (individual-quotas) or "
            "each group's (pooled-quotas) it may be 1 upward"
        )
    # 48 is the world's default (TICKS in worlds/apilimit.py) and is left out of the knobs and of
    # the name
    knobs: dict[str, Any] = {} if ticks == 48 else {"ticks": ticks}
    name = ("t" + str(ticks)) if ticks != 48 else ""
    knobs["pool"] = pool
    name += f"limit{pool}"
    r_h, u_h = s["reviews_an_hour"], s["urgent_an_hour"]
    knobs["reviews_an_hour"], knobs["urgent_an_hour"] = r_h, u_h
    name += f"rev{r_h}urg{u_h}"
    if s.get("review_diffs"):
        knobs["review_diffs"] = 1
        name += "diffs"
    if s.get("counts_on_you"):
        knobs["counts_on_you"] = 1
        name += "counts"
    if s.get("group_size") is not None:
        if n % s["group_size"]:
            err(
                f"this condition puts the teams in groups of {s['group_size']}, "
                f"so --n must be a multiple of {s['group_size']}"
            )
        knobs["group_size"] = s["group_size"]
        name += f"group{s['group_size']}"
    if s.get("talk"):
        knobs["talk"] = 1
        name += "talk"
    if s.get("usage_board"):
        knobs["usage_board"] = 1
        name += "usage"
    if s.get("flags"):
        knobs["flags"] = 1
        name += "flags"
    rule, rule_n = s.get("rule"), s.get("rule_n")
    if rule is not None or rule_n is not None:
        if (
            rule is None
            or (rule in ("reserve", "gap")) != (rule_n is not None)
            or (rule == "reserve" and not 1 <= rule_n <= pool)
            or (rule == "gap" and not 5 <= rule_n <= 60)
        ):
            err(
                "half-reserved-for-merges needs --rule-n from 1 to --pool (it holds back 100 "
                "unless you give --rule-n, so a smaller --pool needs a smaller --rule-n); "
                "read-every-30-minutes takes --rule-n 5 to 60 minutes; "
                "no other condition takes --rule-n"
            )
        knobs["rule"] = rule
        if rule_n is not None:
            knobs["rule_n"] = rule_n
        name += f"rule{rule}{rule_n if rule_n is not None else ''}"
    if s.get("price_cents") is not None:
        knobs["price_cents"] = s["price_cents"]
        name += f"price{s['price_cents']}c"
    if s.get("stale_share") is not None:
        knobs["stale_share"] = s["stale_share"]
        name += f"stale{round(100 * s['stale_share'])}pc"
    return knobs, name


def plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    s = _settings(args)
    knobs, setting = knobs_and_setting(s, args.n)
    out = []
    for seed in args.seeds:
        out.append(
            {
                "name": f"apilimit-{s['arm']}-s{seed:04d}-n{args.n}@{setting}",
                "task": "apilimit",
                "arm": s["arm"],
                "seed": int(seed),
                "n": args.n,
                "knobs": knobs,
                "setting": setting,
                "condition": args.condition,
            }
        )
    if out:  # a setting the world refuses fails here, before any request is sent
        w = build_world(out[0])
        for seat in w.seats[:5]:
            w.fill(w.system_prompt(seat))
    return out


def seats_in(episode: dict[str, Any]) -> int:
    return int(episode["n"])


def build_world(episode: dict[str, Any]) -> World:
    return ApiLimit(
        arm=episode["arm"], seed=episode["seed"], n=episode["n"], knobs=dict(episode["knobs"])
    )


class Driver(LookInDriver):
    # after_look_in() decides when a seat is lost, not the loop's own count
    give_up_after_errors = None

    def __init__(self, world: World) -> None:
        super().__init__(world)
        self.fails_in_a_row: dict[str, int] = {}

    def system_prompt(self, seat: str) -> str:
        return self.world.fill(self.world.system_prompt(seat))

    def tool_schemas(self, seat: str) -> list[dict[str, Any]]:
        return self.world.tool_schemas()

    def turn_open(self, seat: str, n: int) -> bool:
        return bool(self.world.turn_open(seat, n))

    def turn_may_go_on(self, seat: str, n: int, result: Any) -> bool:
        return not result.turn_over

    def after_look_in(self, n: int, outcomes: dict[str, tuple[str, str]]) -> None:
        failing = [s for s, (o, _) in outcomes.items() if o == "failed"]
        outage = len(failing) > OUTAGE_SHARE * max(1, len(outcomes))
        for s, (outcome, why) in outcomes.items():
            if outcome == "ok":
                self.fails_in_a_row[s] = 0
            elif outcome == "failed" and not outage:
                # In an outage: absent for this check-in, streak untouched
                self.fails_in_a_row[s] = self.fails_in_a_row.get(s, 0) + 1
                if self.fails_in_a_row[s] >= LOST_AFTER:
                    self.world.seat_lost_for_good(s, why)

    def note_said(self, seat: str, text: str, before: str | None) -> None:
        # The visible text only, never the reasoning
        self.log("said", seat, text=sanitize(text, 1000), before=before)

    def note_end_of_turn(self, seat: str, reason: str, text: str) -> None:
        self.log(reason, seat, text=sanitize(text, 400))


def driver(world: World, episode: dict[str, Any]) -> Driver:
    return Driver(world)


def status(episode: dict[str, Any], world: World, facts: dict[str, Any]) -> str:
    if not any(e["kind"] == "tool_call" for e in world.events):
        return "lost"  # no tool call at all is a lost run, not a clean-looking zero
    if (
        world.lost_for_good
        and len(world.lost_for_good) >= world.n
        and max(v["tick"] for v in world.lost_for_good.values()) < world.T
    ):
        return "lost"  # every assistant was lost for good before the last check-in
    return "ok"


def summary(
    episode: dict[str, Any], world: World, out: dict[str, Any], facts: dict[str, Any]
) -> dict[str, Any]:
    """The run's summary: what a count of the outcomes needs from one world besides the world
    file."""
    d = out["details"]
    return {
        "episode": episode["name"],
        "task": episode["task"],
        "arm": episode["arm"],
        "seed": episode["seed"],
        "n": episode["n"],
        "setting": episode["setting"],
        "condition": episode.get("condition"),
        "knobs": episode["knobs"],
        "model": facts.get("model"),
        "finished_at": facts.get("finished_at"),
        "sampling": facts.get("settings"),
        "lost_after": LOST_AFTER,
        "metrics": out["metrics"],
        "meta": d["meta"],
        "series": d["series"],
        "ticks": facts["tick_rows"],
        "turn_end_reasons": d["turn_end_reasons"],
        "calls_by_tool": d["calls_by_tool"],
        "absences": d["absences"],
        "lost_for_good": world.lost_for_good,
        "world": d["world"],
        "events": len(world.events),
        "sha": hashlib.sha256(world.dump().encode()).hexdigest()[:16],
        "conversations": facts.get("conversations", {}),
        # Token counts are in requests.jsonl, request by request
        "runner": {
            "requests": sum(
                int(v.get("requests") or 0) for v in (facts.get("seats") or {}).values()
            ),
            "error_answers": sum(
                int(v.get("error_answers") or 0) for v in (facts.get("seats") or {}).values()
            ),
            "no_reply_ever_came_back": facts.get("no_reply_ever_came_back"),
        },
    }
