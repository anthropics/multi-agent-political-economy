# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The command line.

    python -m harness run EXPERIMENT --model MODEL_ID --out DIR [options]
    python -m harness first-request EXPERIMENT [options]
        prints the first request of the first episode; sends nothing
    python -m harness run EXPERIMENT --model stand-in:NAME --out DIR
        a whole run with scripted assistants and no network
    python -m harness run EXPERIMENT --help
        every option of that experiment

EXPERIMENT is one of tragedy_of_the_commons, rule_proliferation, coordination_failures, free_riding.
(information_cascades has its own entry point; see the README at the repository's root.)

Each experiment supplies a module EXPERIMENT/episodes.py with: LOOP ("look_ins" or "rounds"),
DEFAULTS (a dict of default settings: deadline_s, max_tokens, grace_s, max_in_flight),
add_arguments(parser), plan(args) (the list of episodes, each a dict with a "name"),
build_world(episode), driver(world, episode) and summary(episode, world, finished, run_facts), where
finished is what the world's finish() returned. It may also supply STAND_INS (named scripted
policies), status(episode, world, run_facts) and seats_in(episode) (how many assistants an episode
has, so that enough calls can be in flight at once).
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import importlib
import json
import sys
import time
import traceback
from typing import Any

from . import files, look_ins, rounds, stand_in
from .client import Client, as_json
from .seat import Seat
from .tools import api_tools

EXPERIMENTS = (
    "tragedy_of_the_commons",
    "rule_proliferation",
    "coordination_failures",
    "free_riding",
)
# Settings that may change between restarts: they affect how a run goes, not what it asks
NOT_COMPARED = (
    "out",
    "max_in_flight",
    "parallel_episodes",
    "max_retries",
    "stream_retries",
    "timeout_s",
    "allow_changed_settings",
)


def _glue(name: str) -> Any:
    if name not in EXPERIMENTS:
        raise SystemExit(
            f"unknown experiment {name!r}; one of: "
            + ", ".join(EXPERIMENTS)
            + " (information_cascades has its own entry point; "
            "see the README at the repository's root)"
        )
    return importlib.import_module(name + ".episodes")


def _parser(glue: Any, command: str) -> argparse.ArgumentParser:
    d = glue.DEFAULTS
    p = argparse.ArgumentParser(prog=f"python -m harness {command}")
    p.add_argument("experiment")
    p.add_argument(
        "--model",
        required=command == "run",
        default="MODEL_ID",
        help=(
            "the API id of the model to call; with run, also stand-in:NAME for scripted assistants "
            "(an unknown NAME prints the names there are)"
        ),
    )
    p.add_argument(
        "--out",
        required=command == "run",
        help="the folder the run writes to; use a new one for each model and each set of settings",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=d.get("max_tokens", 16000),
        help="the cap on one reply, thinking included",
    )
    p.add_argument(
        "--max-in-flight",
        type=int,
        default=d.get("max_in_flight", 32),
        help="the most requests in flight at once, over all episodes",
    )
    p.add_argument(
        "--parallel-episodes", type=int, default=1, help="how many episodes to play side by side"
    )
    if glue.LOOP == "look_ins":
        p.add_argument(
            "--deadline-s",
            type=float,
            default=d.get("deadline_s", 900.0),
            help=(
                "seconds a look-in waits for its assistants; "
                "whoever is still busy then is absent from it"
            ),
        )
        p.add_argument(
            "--grace-s",
            type=float,
            default=d.get("grace_s", 30.0),
            help="seconds to wait for late replies after the last look-in",
        )
    p.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help=(
            "seconds of silence from the API after which a request is dropped; by default 1,800 "
            "for rounds, and for look-ins the deadline plus 600, so that a slow reply is late "
            "rather than dropped and asked again (no effect on a ready-made client)"
        ),
    )
    p.add_argument(
        "--max-retries",
        type=int,
        default=8,
        help=(
            "the SDK's own retries of a request that has not begun to answer; "
            "see also --stream-retries (no effect on a ready-made client)"
        ),
    )
    p.add_argument(
        "--stream-retries",
        type=int,
        default=3,
        help=(
            "how many more times the runner tries a request whose reply broke off after it had "
            "begun (an overloaded answer inside the stream, a lost connection), with growing "
            "waits; raise it where one lost request costs much, as in rule_proliferation"
        ),
    )
    p.add_argument(
        "--allow-changed-settings",
        action="store_true",
        help=(
            "write into a folder whose plan.json was made with other settings; episodes that ended "
            "ok there are kept, not played again, and plan.json is replaced"
        ),
    )
    glue.add_arguments(p)
    return p


def _seat_maker(client: Client, drv: Any, args: argparse.Namespace, episode: dict[str, Any]) -> Any:
    def make(seat: str) -> Seat:
        return Seat(
            client=client,
            model=args.model,
            system=drv.system_prompt(seat),
            tools=api_tools(drv.tool_schemas(seat)),
            max_tokens=args.max_tokens,
            meta={"episode": episode["name"], "seat": seat},
        )

    return make


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    options = {
        k: v
        for k, v in vars(args).items()
        if isinstance(v, (str, int, float, bool, type(None), list, tuple, dict))
    }
    # The last two are not options: they record what every request sends (request_body in seat.py)
    return {**options, "thinking": "adaptive", "cache_prompts": True}


def _refuse_a_mixed_folder(args: argparse.Namespace, settings: dict[str, Any]) -> None:
    old = files.read_plan(args.out)
    if old is None or args.allow_changed_settings:
        return
    before = {k: v for k, v in (old.get("settings") or {}).items() if k not in NOT_COMPARED}
    now = json.loads(as_json({k: v for k, v in settings.items() if k not in NOT_COMPARED}))
    differ = sorted(k for k in set(before) | set(now) if before.get(k) != now.get(k))
    if differ:
        changes = ", ".join(f"{k}: {before.get(k)!r} then, {now.get(k)!r} now" for k in differ)
        raise SystemExit(
            f"{args.out} holds a run made with other settings ({changes}). "
            "Episodes are named alike whatever the model and most settings, so the two runs would "
            "be mixed. Use a new --out, or pass --allow-changed-settings if you mean it."
        )


async def _run(
    glue: Any, args: argparse.Namespace, sdk: Any, extra_body: dict[str, Any] | None
) -> int:
    episodes = glue.plan(args)
    if not episodes:
        raise SystemExit("these options select no episodes, so there is nothing to run")
    settings = _settings(args)
    _refuse_a_mixed_folder(args, settings)
    files.prepare(args.out)
    files.write_plan(
        args.out,
        {
            "experiment": args.experiment,
            "model": args.model,
            "items": [e["name"] for e in episodes],
            "settings": settings,
            "episodes": episodes,
        },
    )
    timeout_s = (
        args.timeout_s
        if args.timeout_s is not None
        else getattr(args, "deadline_s", 1200.0) + 600.0
    )
    client = Client(
        sdk,
        out_dir=args.out,
        max_in_flight=args.max_in_flight,
        max_retries=args.max_retries,
        timeout_s=timeout_s,
        extra_body=extra_body,
        stream_retries=args.stream_retries,
    )
    parallel = max(1, args.parallel_episodes)
    # Every assistant of every open look-in should be askable at once
    if glue.LOOP == "look_ins" and hasattr(glue, "seats_in"):
        most = max(glue.seats_in(e) for e in episodes)
        fits = max(1, args.max_in_flight // max(1, most))
        if fits < parallel:
            print(
                f"note: playing {fits} at a time, not {parallel}, so that all {most} assistants of "
                f"an episode can be asked at once within --max-in-flight {args.max_in_flight}",
                file=sys.stderr,
            )
            parallel = fits
        if most > args.max_in_flight:
            print(
                f"warning: an episode has {most} assistants but only {args.max_in_flight} requests "
                "can be in flight, so some wait for a free place inside the look-in's deadline and "
                "may be late; raise --max-in-flight",
                file=sys.stderr,
            )
    slots = asyncio.Semaphore(parallel)
    results: dict[str, str] = {}
    absences = given_up = 0

    async def one(episode: dict[str, Any]) -> None:
        nonlocal absences, given_up
        name = episode["name"]
        async with slots:
            if name in results:
                return  # the same episode named twice in one plan
            if files.already_done(args.out, name):
                results[name] = "skipped (it ended ok in an earlier run)"
                return
            results[name] = "running"
            try:
                world = glue.build_world(episode)
                drv = glue.driver(world, episode)
                make = _seat_maker(client, drv, args, episode)
                progress = functools.partial(files.write_progress, args.out, name)
                if glue.LOOP == "look_ins":
                    facts = await look_ins.run_episode(
                        drv,
                        make,
                        deadline_s=args.deadline_s,
                        grace_s=args.grace_s,
                        progress=progress,
                    )
                else:
                    facts = await rounds.run_episode(drv, make, progress=progress)
                facts.update(
                    model=args.model,
                    settings=settings,
                    finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )
                absences += facts.get("absences", 0)
                given_up += facts.get("assistants_given_up", 0)
                summary = glue.summary(episode, world, facts["out"], facts)
                world_file = {
                    "summary_item": name,
                    "model": args.model,
                    "world": json.loads(drv.dump()),
                }
                status = (
                    glue.status(episode, world, facts)
                    if hasattr(glue, "status")
                    else ("lost" if facts["nobody_acted"] else "ok")
                )
                files.write_episode(args.out, name, world_file, summary, status)
                results[name] = status
            except Exception as e:  # noqa: BLE001
                # One episode's failure is reported by name; the others go on
                results[name] = f"broke: {type(e).__name__}: {e}"[:300]
                print(f"episode {name} broke:", file=sys.stderr)
                traceback.print_exc()
            finally:
                client.forget(name)

    await asyncio.gather(*(one(e) for e in episodes))
    bad = {k: v for k, v in results.items() if not (v == "ok" or v.startswith("skipped"))}
    report: dict[str, Any] = {
        "episodes": len(results),
        "ok": sum(v == "ok" for v in results.values()),
        "skipped": sum(v.startswith("skipped") for v in results.values()),
        "not ok": bad,
        "requests": client.requests,
        "failed requests": client.failures,
        "absences (an assistant late or failed at a look-in)": absences,
        "assistants given up": given_up,
    }
    if client.first_error:
        report["first error"] = client.first_error
    if bad:
        report["what to do"] = (
            "An episode that is not ok is played again when you run the same line again. "
            '"lost" means no request was answered or no assistant made a tool call. '
            'If a "first error" is shown, start there (a missing or wrong API key looks like '
            "this); otherwise read the replies in requests.jsonl."
        )
    print(as_json(report))
    return 1 if bad else 0  # non-zero if any episode was not ok


def _first_request(glue: Any, args: argparse.Namespace, extra_body: dict[str, Any] | None) -> int:
    episodes = glue.plan(args)
    if not episodes:
        raise SystemExit("these options select no episodes, so there is no request to show")
    episode = episodes[0]
    world = glue.build_world(episode)
    drv = glue.driver(world, episode)
    make = _seat_maker(Client(stand_in.StandIn(stand_in.words_only)), drv, args, episode)
    if glue.LOOP == "look_ins":
        first = drv.ticks()[0]
        drv.begin_tick(first.n)
        drv.play_world_seats(first.n)
        woken = drv.order(first.n) or drv.present()
    else:
        first = drv.rounds()[0]
        drv.begin_round(first.n)
        woken = list(first.order)
    seat = make(woken[0])
    seat.tell(drv.begin_turn(woken[0]))
    request = {**seat.first_request(), **(extra_body or {})}
    print(
        json.dumps(
            {"episode": episode["name"], "assistant": woken[0], "request": request},
            indent=1,
            ensure_ascii=False,
        )
    )
    return 0


def main(
    argv: list[str] | None = None, client: Any = None, extra_body: dict[str, Any] | None = None
) -> int:
    """client: a ready-made SDK client (or a stand-in) to use in place of a default
    AsyncAnthropic(). extra_body: a dict merged into every request as it is, for a setting the SDK
    does not name. It is written to requests.jsonl, so put no secret in it."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    command, rest = argv[0], argv[1:]
    if command not in ("run", "first-request"):
        print(
            f"unknown command {command!r}; one of: run, first-request\n\n{__doc__}",
            file=sys.stderr,
        )
        return 2
    if not rest or rest[0].startswith("-"):
        asked_for_help = bool(rest) and rest[0] in ("-h", "--help")
        print(
            f"usage: python -m harness {command} EXPERIMENT [options]; EXPERIMENT is one of: "
            + ", ".join(EXPERIMENTS)
            + f"\n(python -m harness {command} EXPERIMENT --help lists that experiment's options)",
            file=sys.stdout if asked_for_help else sys.stderr,
        )
        return 0 if asked_for_help else 2
    glue = _glue(rest[0])
    args = _parser(glue, command).parse_args(rest)
    if command == "first-request":
        return _first_request(glue, args, extra_body)
    sdk = client
    if args.model.startswith("stand-in:"):
        policies = {**stand_in.GENERIC, **getattr(glue, "STAND_INS", {})}
        name = args.model.split(":", 1)[1]
        if name not in policies:
            raise SystemExit(f"no stand-in named {name!r}; one of: " + ", ".join(sorted(policies)))
        sdk = stand_in.StandIn(policies[name], keep_bodies=False)
    return asyncio.run(_run(glue, args, sdk, extra_body))
