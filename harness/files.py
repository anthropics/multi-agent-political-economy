# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The files a run writes: a plan, and for each episode a world file, a summary, a status and a
progress file."""

from __future__ import annotations

import gzip
import json
import os
from typing import Any

from .client import as_json


def prepare(out: str) -> None:
    for sub in ("worlds", "summary", "status", "progress"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)


def world_path(out: str, name: str) -> str:
    return os.path.join(out, "worlds", name + ".json.gz")


def status_of(out: str, name: str) -> str | None:
    """What the run said of an episode when it ended ("ok", "lost", ...), or None if it has not
    ended."""
    try:
        with open(os.path.join(out, "status", name + ".json"), encoding="utf-8") as f:
            return json.load(f)["status"]
    except (OSError, ValueError, KeyError):
        return None


def already_done(out: str, name: str) -> bool:
    """Only an episode that ended ok is skipped, so a stopped run can be started again with the same
    line and an episode that was lost or broke is played again (its world, summary and status files
    are overwritten; requests.jsonl is only ever added to)."""
    return status_of(out, name) == "ok" and os.path.exists(world_path(out, name))


def _write_atomically(path: str, data: bytes) -> None:
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def read_plan(out: str) -> dict[str, Any] | None:
    try:
        with open(os.path.join(out, "plan.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_plan(out: str, plan: dict[str, Any]) -> None:
    _write_atomically(os.path.join(out, "plan.json"), as_json(plan).encode())


def write_progress(out: str, name: str, progress: dict[str, Any]) -> None:
    _write_atomically(os.path.join(out, "progress", name + ".json"), as_json(progress).encode())


def write_episode(
    out: str, name: str, world_file: dict[str, Any], summary: dict[str, Any], status: str
) -> None:
    # mtime=0: the same episode gives the same bytes
    _write_atomically(world_path(out, name), gzip.compress(as_json(world_file).encode(), mtime=0))
    _write_atomically(os.path.join(out, "summary", name + ".json"), as_json(summary).encode())
    # Last: it says the episode has ended
    _write_atomically(
        os.path.join(out, "status", name + ".json"), as_json({"status": status}).encode()
    )
