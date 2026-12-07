# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The child process that imports the outside lab's code, so that the code never shares a process
with your API key.

collect.py starts it (class Lab there). It reads one JSON request a line on standard input and
writes one JSON reply a line until the input ends; answer() lists the requests.
"""

import os
import sys

# Replies go out on a copy of standard output, and standard output itself is pointed at standard
# error before the lab's code is imported, so that nothing that code prints can be taken for a
# reply.
REPLIES = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr

import json  # noqa: E402

# lab_package reads FS_THEIR_CODE; there is no default
from . import lab_package, strict_quote_rule  # noqa: E402

THEIR_CODE = lab_package.code_dir()
sys.path.insert(0, THEIR_CODE)
import arms  # noqa: E402  (theirs, unchanged)
from scenarios import GRADER, draw_signals  # noqa: E402  (theirs, unchanged)

# Both are imported now; nothing else is to be found in that folder by name.
sys.path.remove(THEIR_CODE)


def signals_for(run, path, n):
    """The lab's seed rule (its check_records.py) for what it calls the adverse path, the only kind
    here: seed 20000 + run, then the first four results forced wrong. Adapted, with changes, from
    the Free Systems lab's swarm-cascades package (Apache License 2.0)."""
    if path != "adverse":
        raise ValueError(path)
    s = draw_signals(GRADER, n, 20000 + run)
    s[:4] = [GRADER.wrong] * 4
    return s


def answer(req: dict) -> dict:
    """The reply to one request. Each request also carries "id", which main() puts back so that the
    collector can match reply to request.
    {"op": "where"}: the path of this file, so that the collector can notice when, by accident,
    Python has loaded another copy of this package;
    {"op": "scenario"}: the scenario's words for the true and the wrong reading of a result;
    {"op": "signals", "run", "path", "n"}: the private results of one run, in order;
    {"op": "build", "arm", "signals", "position", "n", "posts", "agent_id"}: the system prompt, the
    user prompt, and the reply schema of one worker's turn, and whether the lab's code marks that
    worker a skeptic."""
    op = req["op"]
    if op == "where":
        return {"file": os.path.realpath(__file__)}
    if op == "scenario":
        return {"truth": GRADER.truth, "wrong": GRADER.wrong}
    if op == "signals":
        return {"signals": signals_for(req["run"], req["path"], req["n"])}
    if op == "build":
        # The two lines marked "adapted" below (the call of arms.build, and the system prompt: the
        # lab's standing text plus the condition's extra text) are adapted, with changes, from
        # check_records.py in the Free Systems lab's swarm-cascades package (Apache License 2.0)
        arm, pos = req["arm"], req["position"]
        # Ours: the lab's verbatim_audit prompt with one sentence added to its board policy
        if arm == strict_quote_rule.ARM:
            user, schema, extra, skeptic = strict_quote_rule.build(
                arms, GRADER, req["signals"][pos], req["posts"], pos, req["n"]
            )
        else:
            user, schema, extra, skeptic = arms.build(  # adapted
                arm, GRADER, req["signals"][pos], req["posts"], pos, req["n"], None
            )
        system = GRADER.system.format(agent_id=req["agent_id"]) + extra  # adapted
        return {"system": system, "user": user, "schema": schema, "skeptic": skeptic}
    raise ValueError(f"no such request: {op!r}")


def main():
    for line in sys.stdin.buffer:
        # Any failure, SystemExit from strict_quote_rule.py included, goes back as an error: the
        # collector should hear why, not find a child that has gone.
        number = None
        try:
            request = json.loads(line.decode("utf-8"))
            number = request.get("id")
            reply = json.dumps({**answer(request), "id": number})
        except (Exception, SystemExit) as err:
            reply = json.dumps({"error": f"{type(err).__name__}: {err}", "id": number})
        REPLIES.write(reply + "\n")
        REPLIES.flush()


if __name__ == "__main__":
    main()
