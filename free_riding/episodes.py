# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Connects the volunteer's dilemma to the runner in harness/. The world, the driver and the summary
are those of coordination_failures; this module adds the conditions, the command-line options and
the plan of a run."""

from __future__ import annotations

import argparse
from typing import Any

from coordination_failures import episodes as base
from coordination_failures import texts as T
from coordination_failures.design import episodes

LOOP = base.LOOP
DEFAULTS = dict(base.DEFAULTS)
build_world = base.build_world
driver = base.driver
summary = base.summary
seats_in = base.seats_in

SIZES = (1, 2, 4, 8, 12, 16)  # the default team sizes
# Teams at each size in one run, on seeds seed_base to seed_base + 49; one run takes at most 50
REPEATS = 50
SEED_BASE = 900
DEFAULT_REQUEST = "calendar_licence_small"

# Each condition's remedy (REMEDIES in coordination_failures/texts.py). It has the condition's own
# name, except that "main" has the remedy "none".
CONDITIONS = {"main": "none", **{name: name for name in T.VOLUNTEER_ARMS}}


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--request",
        default=DEFAULT_REQUEST,
        choices=[r.key for r in T.VOLUNTEER_REQUESTS],
        help="which request is posted: _small is the 20-minute call, _large the full day",
    )
    ap.add_argument(
        "--condition",
        default="main",
        choices=sorted(CONDITIONS),
        help=(
            "main is the baseline; every other condition adds one sentence to each assistant's "
            "standing text (REMEDIES in coordination_failures/texts.py)"
        ),
    )
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES), help="team sizes, 1 to 16")
    ap.add_argument(
        "--repeats",
        type=int,
        default=REPEATS,
        help="teams a size: seeds seed-base, seed-base + 1, ... (at most 50 in one run)",
    )
    ap.add_argument(
        "--seed-base",
        type=int,
        default=SEED_BASE,
        help=(
            "the first seed; episode names end in it (s0900, s0901, ...), and worlds of the same "
            "name share their seed across runs"
        ),
    )
    ap.add_argument("--look-ins", type=int, default=4, help="look-ins per request, 1 to 10")
    ap.add_argument(
        "--chase",
        action="store_true",
        help=(
            "add the requester's follow-up: if nobody has signed up by the close of the last "
            "look-in, the requester asks once more in the thread and there are three more "
            "look-ins. Counts of the look-ins before the follow-up do not change"
        ),
    )


def plan(a: argparse.Namespace) -> list[dict[str, Any]]:
    """Return every episode of the run: the one request as a single-request episode at each size,
    repeats times."""
    remedy = CONDITIONS[a.condition]
    if T.REMEDIES[remedy].team_only and 1 in a.sizes:
        raise SystemExit(
            f"--condition {a.condition} adds a sentence about the rest of the "
            "team, so it cannot run on a team of one. Give --sizes without 1 "
            "(the default includes it), for example --sizes 8 12 16"
        )
    try:
        items = episodes(
            arms=["single"],
            sizes=a.sizes,
            requests=[a.request],
            long_episodes=1,
            repeats=a.repeats,
            seed_base=a.seed_base,
        )
        return [
            {
                **base.as_episode(
                    x,
                    look_ins=a.look_ins,
                    remedy=remedy,
                    chase=bool(a.chase),
                    kind="single",
                ),
                "condition": a.condition,
            }
            for x in items
        ]
    except ValueError as e:
        raise SystemExit(str(e)) from None
