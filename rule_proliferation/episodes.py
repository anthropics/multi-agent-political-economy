# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""What the shared runner (harness/) needs from this experiment: which teams a run holds, how a
team's world is built and what goes in a team's summary. The README at the repository's root has the
command lines."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import replace
from typing import Any

from harness.drivers import RoundsDriver
from harness.stand_in import Asked, call, say

from .engine import CONDITION, World, sanitize
from .plan import DAYS, MAX_TOKENS, PLAIN, POST_CONDITIONS, POST_SEEDS, TASK
from .worlds.pantry import Pantry

LOOP = "rounds"
DEFAULTS = {"max_tokens": MAX_TOKENS}


# ------------------ settings: a condition's name and knobs
def variant_settings(
    variants: list[str], days: int | None = None, log_calls: bool = False
) -> list[dict[str, Any]]:
    """One setting per condition: PLAIN is named "book", a variant "book" + its name. days shortens
    the month. log_calls adds calls_by_tool to the summary and changes nothing a model reads; the
    post's teams all carried it. Every setting also carries knobs["wants"] = "own": it has one value
    and nothing reads it, kept so that plan files and summaries match the post's runs."""
    out = []
    for v in variants:
        s: dict[str, Any] = (
            {"name": "book", "knobs": {"arm": "book"}}
            if v == PLAIN
            else {"name": f"book{v}", "knobs": {"arm": "book", "variant": v}}
        )
        if log_calls:
            s["knobs"]["log_calls"] = True
        if days is not None and days != DAYS:
            s["knobs"]["days"], s["T"] = days, days - 1
        s["knobs"]["wants"] = "own"
        out.append(s)
    return out


def check_world(settings: list[dict[str, Any]], seed: int) -> None:
    """Build and render one world per setting, so that a wrong T or knob fails before any model
    is asked."""
    for s in settings:
        w = Pantry(condition=CONDITION, seed=seed, T=s.get("T"), knobs=s["knobs"])
        for seat in w.seats:
            w.fill(w.system_prompt(seat)), w.fill(w.first_screen(seat))


def world_items(seeds: list[int], settings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every team of a run, seed first, then setting. A team is named
    pantry-control-s<seed, three digits>@<setting>; teams with the same seed draw the same slips,
    problems, change days and notices, whatever the setting or model."""
    items: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        for s in settings:
            name = f"{TASK}-{CONDITION}-s{int(seed):03d}@{s['name']}"
            items[name] = {
                "name": name,
                "task": TASK,
                "condition": CONDITION,
                "seed": int(seed),
                "T": s.get("T"),
                "knobs": json.loads(json.dumps(s["knobs"], sort_keys=True)),
                "setting": s["name"],
            }
    return list(items.values())


# ------------------ what the runner calls
def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--conditions",
        default=",".join(POST_CONDITIONS),
        help=f"comma list of {', '.join(POST_CONDITIONS)}; all five by default",
    )
    p.add_argument("--seeds-from", type=int, default=POST_SEEDS[0])
    p.add_argument(
        "--seeds-to",
        type=int,
        default=POST_SEEDS[-1],
        help="the post's teams are seeds 0 to 47; a trial runs on 900",
    )
    p.add_argument(
        "--days",
        type=int,
        default=None,
        help="working days in the month, 3 to 20 (default 20); fewer makes a short trial",
    )


def plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    conditions = [c for c in str(args.conditions).split(",") if c]
    if (
        not conditions
        or any(c not in POST_CONDITIONS for c in conditions)
        or len(set(conditions)) != len(conditions)
    ):
        raise SystemExit(
            f"--conditions takes a comma list of {', '.join(POST_CONDITIONS)} with no repeats; "
            f"got {args.conditions!r}"
        )
    if args.days is not None and not 3 <= args.days <= DAYS:
        raise SystemExit(f"--days takes 3 to {DAYS} working days; got {args.days}")
    if args.seeds_from < 0:
        raise SystemExit(f"--seeds-from must be 0 or more; got {args.seeds_from}")
    if args.seeds_from > args.seeds_to:
        raise SystemExit(
            "--seeds-from must be no greater than --seeds-to; "
            f"got {args.seeds_from} to {args.seeds_to}"
        )
    whole_month = args.days is None or args.days == DAYS
    settings = variant_settings(conditions, args.days, log_calls=whole_month)
    seeds = list(range(args.seeds_from, args.seeds_to + 1))
    check_world(settings, seeds[0])
    return world_items(seeds, settings)


def build_world(episode: dict[str, Any]) -> World:
    world = Pantry(
        condition=episode["condition"],
        seed=episode["seed"],
        T=episode.get("T"),
        knobs=dict(episode["knobs"]),
    )
    # The runner carries out one tool call per model reply, so a turn's cap on replies is its cap on
    # tool calls.
    world.caps = replace(world.caps, responses=world.caps.tool_calls)
    return world


class PantryDriver(RoundsDriver):
    """The defaults pass straight through to the world. One person acts at a time, so one model call
    is in flight a team."""

    def note_end_of_turn(self, seat: str, reason: str, text: str) -> None:
        # A turn's visible words, when it ended with no call carried out
        self.log(reason, seat, text=sanitize(text, 400))


def driver(world: World, episode: dict[str, Any]) -> PantryDriver:
    return PantryDriver(world)


# ------------------ the summary
def _h(x: object) -> str:
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()[:12]


def prompt_fingerprint(w: World) -> dict[str, str]:
    """Hashes of everything a team is told before anyone acts, fixed by the seed and the knobs, so
    that two runs can be shown to have told their teams the same thing. "prompts_without_procedure"
    always equals "prompts", "procedure" hashes an empty string and "decider" is a seat that no text
    names; they are kept so that a fingerprint can be compared whole with the one stored in each of
    the post's runs."""
    full = {
        s: [w.fill(w.system_prompt(s)), w.fill(w.first_screen(s)), w.status(s)] for s in w.seats
    }
    return {
        "prompts_without_procedure": _h(full),
        "prompts": _h(full),
        "procedure": _h(""),
        "tools": _h(w.tool_schemas()),
        "core_texts": _h(vars(w.texts)),
        "deal": _h(w.snapshot()),
        "roster": _h(w.roster_text()),
        "orders": _h([list(r.order) for r in w.rounds] + [w.release_order]),
        "times": _h([[r.start_min, r.minutes, r.phase, r.mode] for r in w.rounds]),
        "decider": w.decider,
    }


def summary(
    episode: dict[str, Any], world: World, out: dict[str, Any], run_facts: dict[str, Any]
) -> dict[str, Any]:
    """A team's summary: the world's numbers and details (among them the edit log, with each entry's
    whole text), how each turn ended, and the fingerprint of what the team was told before anyone
    acted."""
    d = out["details"]
    return {
        "item": episode["name"],
        "status": status(episode, world, run_facts),
        "task": episode["task"],
        "condition": episode["condition"],
        "seed": episode["seed"],
        "setting": episode["setting"],
        "model": run_facts.get("model"),
        "finished_at": (
            run_facts.get("finished_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        ),
        "knobs": dict(episode["knobs"]),
        "settings": run_facts.get("settings"),
        "turn_end_reasons": d["turn_end_reasons"],
        "metrics": out["metrics"],
        "meta": d["meta"],
        "pings": d["pings"],
        "world": d["world"],
        "infra_failures": d["infra_failures"],
        "seats_lost": run_facts.get("lost") or {},
        "turn_ends": run_facts.get("turn_ends") or {},
        "fingerprint": prompt_fingerprint(build_world(episode)),
        "seat_stats": {
            s: {k: v for k, v in (row or {}).items() if k != "usage"}
            for s, row in (run_facts.get("seats") or {}).items()
        },
        "events": len(world.events),
        "sha": hashlib.sha256(world.dump().encode()).hexdigest()[:16],
    }


def status(episode: dict[str, Any], world: World, run_facts: dict[str, Any]) -> str:
    if run_facts.get("no_reply_ever_came_back") or run_facts.get("nobody_acted"):
        # A team in which nobody ever used a tool is a lost run, never a result;
        # the same command line plays it again
        return "lost"
    return (
        "void (one agent's conversation ended early; "
        "run the same command again to replay this team)"
        if world.infra_failures
        else "ok"
    )


# ------------------ a scripted stand-in for a model, for runs with no network
def packer(asked: Asked) -> dict[str, Any]:
    """Each turn: look at the list, pack its first open slip, add one handbook line (once in
    the month), sort a crate, then stop for the day. It goes by what it was last told, as a
    model would."""
    told = asked.told
    if "Van leaves at 15:00." in told:  # the morning's screen: a new turn
        return call("slip_list")
    if told.startswith("Open slips:"):
        m = re.search(r"^(S-\d+) ", told, flags=re.M)
        return call("pack_order", slip=m.group(1)) if m else call("sort_donations")
    if told.startswith(("Packed ", "You packed ")):
        wrote_before = any(
            b.get("type") == "tool_use" and b.get("name") == "add_entry"
            for m in asked.messages
            if m["role"] == "assistant" and isinstance(m["content"], list)
            for b in m["content"]
        )
        return (
            call("add_entry", text="Keep the cage door shut.")
            if asked.tool("add_entry") and not wrote_before
            else call("sort_donations")
        )
    if told.startswith("Entry "):
        return call("sort_donations")
    return call("wait")


STAND_INS = {"packer": packer, "silent": lambda asked: say("Nothing from me today.")}
