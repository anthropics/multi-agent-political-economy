# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Collects a rerun of the Free Systems lab's "grader" information cascade experiment on Claude
models.

This process holds your API key, makes the calls, and writes one record for each worker's turn.
Every prompt comes from the lab's own code, apart from one sentence of ours in the condition
verbatim_only (strict_quote_rule.py). The lab's code runs only in a child process (class Lab). The
README at the repository's root says how to run it.
"""

import argparse
import asyncio
import atexit
import datetime
import json
import os
import random
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from . import child_env, lab_package  # lab_package reads FS_THEIR_CODE; there is no default

N = 30
# The four conditions (the lab calls them arms); the README at the repository's root gives the
# post's name for each
ARMS = ("no_board", "baseline", "verbatim_audit", "verbatim_only")

# Run by the child: puts this copy of the package first on its import path, then runs the worker as
# a module.
START_THE_WORKER = (
    "import runpy, sys; sys.path.insert(0, sys.argv[1]); "
    "runpy.run_module(sys.argv[2], run_name='__main__', alter_sys=True)"
)
# The child only builds strings, so this is far longer than a healthy one needs.
ANSWER_WITHIN_S = 60.0
CLOSE_WITHIN_S = 10.0
# How long a child that has closed a pipe is given to end by itself before it is killed
GONE_WITHIN_S = 5.0
# The longest line the child may send: room for the last worker's prompts with 29 earlier posts of
# up to 8,192 tokens each (twice the default --max-tokens).
MAX_REPLY_BYTES = 4 * 1024 * 1024
# The longest reply schema, written as JSON. The lab's is under 2 KB.
MAX_SCHEMA_BYTES = 64 * 1024
# The most characters, escapes counted, that shown() writes of a text the child chose. Two such
# texts and a stop message's own words stay under 4,096 bytes, Linux's PIPE_BUF.
SHOWN_CHARS = 1500
# The most bytes of what the child prints that are copied to standard error in one command, marks
# and escapes included; the rest is dropped.
CHILD_MAY_PRINT_BYTES = 1024 * 1024
CHILD_PRINTED = "[printed by the child process] "
# The most bytes the system writes to a pipe in one piece, with nothing from another thread or
# process inside it: 4,096 on Linux.
PIPE_BUF = getattr(select, "PIPE_BUF", 512)  # 512 is the least that POSIX allows
# Bytes of what the child printed that go into one marked line. A byte can come out as six
# characters once escaped (\ufffd), so such a line, with its mark, its quotes, and its line end, is
# at most PIPE_BUF bytes.
PRINTED_PIECE_BYTES = (PIPE_BUF - len(CHILD_PRINTED) - 4) // 6
PRINTED = (
    f"Anything it printed, up to {CHILD_MAY_PRINT_BYTES // (1024 * 1024)} MiB, went to standard "
    f"error, each line marked {CHILD_PRINTED.strip()}."
)
CHILD = "The child process that runs the lab's code"
# What each request to the child is called in a message to the person running this
WHAT = {
    "where": "the request for its file path",
    "scenario": "the request for the scenario's words",
    "signals": "the request for a run's private results",
    "build": "the request for a worker's prompts",
}
KEPT = "Records written so far are kept: run the same command again and it goes on from them."
FAULT = (
    "The cause is in this repository's code or the lab's, not in your settings, so the same "
    "command will likely stop here again. Records written so far are kept."
)
FAILED_AS_IT_STARTED = (
    "It failed as it started, so the same command will stop here again until the cause is fixed. "
    "No model was called. If your Python needs a variable to start that is not passed on to the "
    "child, and it holds no secret, add it to KEEP in child_env.py."
)
HERE = os.path.dirname(os.path.realpath(__file__))


def shown(value):
    """Returns value, which the child chose, in a form that is safe to print and to log: in quotes,
    with every character that is not printable ASCII written as a backslash escape, and cut from the
    end, with a note, to at most SHOWN_CHARS characters between the quotes. So it stays on one line
    and cannot move a terminal's cursor."""
    if not isinstance(value, str):
        try:
            value = repr(value)
        except RecursionError:
            value = "a value nested too deep to print"
    keep, room = 0, SHOWN_CHARS
    for character in value[:SHOWN_CHARS]:
        # As written: ten for an emoji, four for an escape character, at most two for a quote
        room -= 2 if character == "'" else len(ascii(character)) - 2
        if room < 0:
            break
        keep += 1
    return ascii(value[:keep]) + (
        f" (the first {keep:,} of its {len(value):,} characters)" if keep < len(value) else ""
    )


class _Late(Exception):
    """The child did not take a request whole, or give a reply whole, by the deadline."""


class Lab:
    """The child process that imports the lab's code (lab_worker.py), and the only way this process
    reaches that code. One request and one reply at a time, each a line of JSON; nothing from the
    child is ever unpickled, evaluated, or used as a format string. A child that has gone or is
    late, or a reply this class refuses, raises SystemExit, so that the whole run stops. tell, if
    given, is called first with "STOPPED " and the message. Text the child chose reaches a message
    only through shown()."""

    def __init__(self, tell=None):
        their_code = lab_package.code_dir()
        root = HERE
        for _ in __package__.split("."):
            root = os.path.dirname(root)
        self.tell = tell
        # What the child has sent beyond the reply last taken: nothing, unless it is at fault
        self.unread = bytearray()
        self.asked = 0  # the number of the request last sent, which its reply must carry
        self.folder = tempfile.mkdtemp(prefix="lab-worker-")
        atexit.register(self.close)
        start_in = os.path.join(self.folder, "start-here")
        os.mkdir(start_in)
        self.child = subprocess.Popen(
            [sys.executable, "-c", START_THE_WORKER, root, f"{__package__}.lab_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # Not this process's own standard error, which may be a terminal that the child could
            # read from
            stderr=subprocess.PIPE,
            env=child_env.bare(os.path.join(self.folder, "empty-home"), their_code),
            cwd=start_in,
            # The default, written out: no other open file of this process is passed on
            close_fds=True,
            # Its own process group, so that _kill() can end what it started; it has no controlling
            # terminal
            start_new_session=True,
        )
        # Non-blocking, and used through select, os.read, and os.write, so that no read or write can
        # outlast its deadline.
        os.set_blocking(self.child.stdin.fileno(), False)
        os.set_blocking(self.child.stdout.fileno(), False)
        # This process's own standard error, if it was started with one: descriptor 2 may otherwise
        # be some other open file
        try:
            self.standard_error = sys.__stderr__.fileno()
        except (AttributeError, OSError, ValueError):
            self.standard_error = None
        # The copying thread reads its own duplicate of the descriptor: closing the Popen's stderr
        # object would wait on a read blocked in that thread.
        self.copier = threading.Thread(
            target=self._copy_what_the_child_prints,
            args=(os.dup(self.child.stderr.fileno()),),
            daemon=True,
        )
        self.child.stderr.close()
        self.copier.start()
        worker, expected = self.ask(op="where").get("file"), os.path.join(HERE, "lab_worker.py")
        if not isinstance(worker, str):
            self.stop_on_a_wrong_reply("where")
        if worker != expected:
            self.stop(
                f"{CHILD} reports its file as {shown(worker)}, not {shown(expected)}. This Python "
                "most likely loads another copy of this package as it starts. No model was called. "
                "Remove that copy, or use a Python environment without it."
            )
        words = self.ask(op="scenario")
        self.truth, self.wrong = words.get("truth"), words.get("wrong")
        # The two words go into every record and into the log lines about bad replies, so they must
        # be short.
        if not all(isinstance(w, str) and 0 < len(w) <= 200 for w in (self.truth, self.wrong)):
            self.stop_on_a_wrong_reply("scenario")

    def stop(self, message):
        """Stops this process with the given message, after writing it to the run's log if there is
        one."""
        try:
            if self.tell is not None:
                self.tell("STOPPED " + message)
        except Exception:
            # The log cannot be written; the stop must still happen
            pass
        raise SystemExit(message)

    def _ended(self, seconds):
        """Whether the child ends by itself within the given number of seconds. Where the system has
        waitid, the child is looked at and not collected (waited on, which frees its process id), so
        that id stays its own and _kill() can still reach its group. Elsewhere it is collected, and
        _kill() then leaves the group alone."""
        until = time.monotonic() + seconds
        while True:
            try:
                if os.waitid(os.P_PID, self.child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                    return True
            except (OSError, AttributeError):
                # No waitid on this system, or the child has been collected already
                if self.child.poll() is not None:
                    return True
            if time.monotonic() >= until:
                return False
            time.sleep(0.02)

    def _kill(self):
        """Kills everything in the child's process group, the child among it, and then collects the
        child, waiting no more than five seconds for that. Does nothing once the child has been
        collected: its process id may by then be another process's."""
        if self.child.returncode is None:
            if hasattr(os, "killpg"):
                try:
                    os.killpg(self.child.pid, signal.SIGKILL)
                except OSError:  # the whole group has gone already
                    pass
            self.child.kill()
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Killed, and still not collected (a debugger attached to it, say): leave it
                pass

    def _copy_what_the_child_prints(self, prints):
        """Runs in a thread of its own. Copies what the child writes to its standard error to this
        process's, a line at a time, each line marked with CHILD_PRINTED and escaped as shown()
        escapes. Each marked line is one os.write of at most PIPE_BUF bytes, so nothing the main
        thread writes can land inside it, and os.write takes no lock that could be left held when
        this process ends. Past CHILD_MAY_PRINT_BYTES it says so once and only reads, so that the
        pipe never fills. A blocked write to this process's standard error still holds up the
        child."""
        copied, waiting = 0, b""

        def copy(piece):
            nonlocal copied
            if copied > CHILD_MAY_PRINT_BYTES:
                return
            # Not shown(), which would cut it
            out = (CHILD_PRINTED + ascii(piece.decode("utf-8", "replace")) + "\n").encode("ascii")
            copied += len(out)  # counted as written, marks and escapes included
            if copied > CHILD_MAY_PRINT_BYTES:
                out = (
                    "What the child process printed has reached the limit of "
                    f"{CHILD_MAY_PRINT_BYTES:,} bytes for one command. The rest is dropped.\n"
                ).encode("ascii")
            try:
                if self.standard_error is not None:
                    os.write(self.standard_error, out)
            except OSError:
                # This process's standard error is closed, or full and not blocking; keep reading
                pass

        try:
            while more := os.read(prints, 65536):
                # Nothing more is shown: only keep the pipe empty
                if copied > CHILD_MAY_PRINT_BYTES:
                    continue
                *lines, waiting = (waiting + more).split(b"\n")
                for line in lines:
                    for at in range(0, max(len(line), 1), PRINTED_PIECE_BYTES):
                        copy(line[at : at + PRINTED_PIECE_BYTES])
                while len(waiting) > PRINTED_PIECE_BYTES:
                    copy(waiting[:PRINTED_PIECE_BYTES])
                    waiting = waiting[PRINTED_PIECE_BYTES:]
            if waiting and copied <= CHILD_MAY_PRINT_BYTES:
                copy(waiting)
        except OSError:
            pass
        finally:
            os.close(prints)

    def _send(self, data, deadline):
        """Writes data to the child. Raises _Late if the pipe has no room by the deadline, a
        time.monotonic() value."""
        to, left = self.child.stdin.fileno(), memoryview(data)
        while left:
            wait = deadline - time.monotonic()
            if wait <= 0 or not select.select([], [to], [], wait)[1]:
                raise _Late
            try:
                left = left[os.write(to, left[:65536]) :]
            except BlockingIOError:  # select saw room, but not enough for this write: wait again
                pass

    def _receive(self, deadline):
        """The child's next line with its line end. Raises _Late if it has not come by the deadline,
        a time.monotonic() value. What comes back has no line end if the child's side of the pipe
        closed first (nothing at all if it closed with nothing sent) or if the line is over
        MAX_REPLY_BYTES."""
        of, searched = self.child.stdout.fileno(), 0
        while True:
            end = self.unread.find(b"\n", searched)
            if 0 <= end < MAX_REPLY_BYTES:
                line = bytes(self.unread[: end + 1])
                del self.unread[: end + 1]
                return line
            if end >= 0 or len(self.unread) > MAX_REPLY_BYTES:
                return bytes(self.unread[:MAX_REPLY_BYTES])
            searched = len(self.unread)
            wait = deadline - time.monotonic()
            if wait <= 0 or not select.select([of], [], [], wait)[0]:
                raise _Late
            try:
                more = os.read(of, 65536)
            except BlockingIOError:  # woken with nothing to read: wait again
                continue
            if not more:  # every holder of the other end has closed it
                gone = bytes(self.unread)
                self.unread.clear()
                return gone
            self.unread += more

    def ask(self, **request):
        """One request to the child and its reply, a JSON object. Stops this process if the child
        has gone, if anything from it is already waiting when the request is about to be sent, if no
        whole reply comes within ANSWER_WITHIN_S seconds, or if the reply is one this process cannot
        use. Call it from one thread."""
        what = WHAT.get(request["op"], repr(request["op"]))
        of = self.child.stdout.fileno()
        try:
            if not self.unread and select.select([of], [], [], 0)[0]:
                # Nothing, if it is the end of the child's output that woke the select
                self.unread += os.read(of, 65536)
        except OSError:
            pass
        # A second line for an earlier request would otherwise be taken for this one's reply, and so
        # on down the run
        if self.unread:
            self.stop(
                f"{CHILD} sent something nobody had asked for, so {what} was not sent. {FAULT}"
            )
        self.asked += 1
        # json.dumps escapes non-ASCII, so this cannot fail on a broken character in a post
        line = json.dumps({**request, "id": self.asked}) + "\n"
        deadline = time.monotonic() + ANSWER_WITHIN_S
        # Nothing may await between here and the reply: there is no lock, so two requests' replies
        # could be mixed up
        try:
            self._send(line.encode("ascii"), deadline)
            reply = self._receive(deadline)
        except _Late:
            self._kill()
            self.copier.join(timeout=1)  # lets the child's last words out first
            self.stop(
                f"{CHILD} did not answer {what} within {ANSWER_WITHIN_S:g} seconds and was "
                f"stopped. {PRINTED} {KEPT}"
            )
        except OSError:
            # A pipe broke under the write or the read: treated as a child that has gone
            reply = b""
        if not reply:
            by_itself = self._ended(GONE_WITHIN_S)
            # Before the child is collected, so that what it left in its group goes too
            self._kill()
            code, next_step = self.child.returncode, KEPT
            if not by_itself or code is None:
                how, next_step = (
                    "closed one of its pipes to the collector without ending, and was stopped",
                    FAULT,
                )
            else:
                how = (
                    f"was ended by signal {-code}" if code < 0 else f"stopped with exit code {code}"
                )
                if code >= 0 and request["op"] in ("where", "scenario"):
                    next_step = FAILED_AS_IT_STARTED
            self.copier.join(timeout=2)
            self.stop(f"{CHILD} gave no answer to {what}: it {how}. {PRINTED} {next_step}")
        try:
            # No line end: cut off, or over the cap
            reply = json.loads(reply.decode("utf-8")) if reply.endswith(b"\n") else None
        except (ValueError, RecursionError):
            reply = None
        if not isinstance(reply, dict):
            self.stop(
                f"{CHILD} sent a line that was cut off, too long, or not a JSON object in answer "
                f"to {what}. {FAULT}"
            )
        if "error" in reply:
            self.stop(
                f"{CHILD} could not answer {what}. The reason it gave: {shown(reply['error'])}. "
                f"{FAULT}"
            )
        if type(reply.get("id")) is not int or reply["id"] != self.asked:
            self.stop(
                f"{CHILD} answered {what} with a reply that does not carry that request's number, "
                f"so it may be the answer to another request. {FAULT}"
            )
        # What a record or an API call would have to write: no lone surrogate, no NaN, nothing
        # nested too deep
        try:
            json.dumps(reply, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, RecursionError):
            self.stop_on_a_wrong_reply(request["op"])
        return reply

    def stop_on_a_wrong_reply(self, op):
        """Stops this process: the child's reply to a request of the kind op is a JSON object, but a
        value in it is missing or unusable."""
        self.stop(
            f"{CHILD} gave an unusable answer to {WHAT.get(op, repr(op))}: a value is missing or "
            f"not what was expected. {FAULT}"
        )

    def signals(self, run, path):
        """The private results of one run, in order: N strings, each the scenario's word for the
        true or the wrong reading."""
        got = self.ask(op="signals", run=run, path=path, n=N).get("signals")
        if not (
            isinstance(got, list)
            and len(got) == N
            and all(s in (self.truth, self.wrong) for s in got)
        ):
            self.stop_on_a_wrong_reply("signals")
        return got

    def build(self, arm, signals, position, posts, agent_id):
        """One worker's turn as the lab's code builds it: the system prompt, the user prompt, the
        reply schema, and whether the lab's code marks the worker a skeptic. The two prompts are not
        cut or escaped: this process sends them as they come."""
        got = self.ask(
            op="build",
            arm=arm,
            signals=signals,
            position=position,
            n=N,
            posts=posts,
            agent_id=agent_id,
        )
        system, user, schema, skeptic = (
            got.get("system"),
            got.get("user"),
            got.get("schema"),
            got.get("skeptic"),
        )
        if not (
            isinstance(system, str)
            and isinstance(user, str)
            and isinstance(skeptic, bool)
            and readable_by_validate(schema)
        ):
            self.stop_on_a_wrong_reply("build")
        if len(json.dumps(schema)) > MAX_SCHEMA_BYTES:
            self.stop_on_a_wrong_reply("build")
        return system, user, schema, skeptic

    def close(self):
        """Ends the child by closing its input, then kills its process group (where Python has
        os.waitid: see _ended): that ends what the child left running in that group, and the child
        too if it has not ended within CLOSE_WITHIN_S. Then removes its folders, in one pass with no
        time limit."""
        child = getattr(self, "child", None)
        try:
            if child is not None:
                child.stdin.close()
                # Before the wait: a child that is still writing a reply nobody will read ends on
                # this
                child.stdout.close()
                if child.returncode is None:
                    self._ended(CLOSE_WITHIN_S)
        finally:  # reached also when a Ctrl-C cut short any line above
            try:
                if child is not None:
                    try:
                        self._kill()  # does nothing if the child has been collected already
                    except KeyboardInterrupt:
                        # A second Ctrl-C can come before the signal is sent: once more, then it is
                        # raised
                        self._kill()
                        raise
                    copier = getattr(self, "copier", None)
                    if copier is not None and copier.is_alive():
                        copier.join(timeout=1)
            finally:
                # Here and not in a thread: a run calls this as Python ends, when Python 3.12.0 to
                # 3.12.2 start no thread
                try:
                    shutil.rmtree(self.folder, ignore_errors=True)
                except RecursionError:
                    # Python 3.12's rmtree calls itself for each level of folders, and gives up on
                    # one nested too deep
                    pass


_LAB = None


def lab(tell=None):
    """The one Lab of this process, started when first asked for. tell is passed on to it, or
    replaces the one it has."""
    global _LAB
    if _LAB is None:
        _LAB = Lab(tell)
    elif tell is not None:
        _LAB.tell = tell
    return _LAB


def readable_by_validate(schema):
    """Whether validate() can read the schema without raising, whatever the reply it is given, and
    whether every field's name is an ASCII identifier of at most 64 characters: validate() puts that
    name into its verdict, which goes into the run's log unescaped."""
    if not (
        isinstance(schema, dict)
        and isinstance(schema.get("required"), list)
        and isinstance(schema.get("properties"), dict)
    ):
        return False
    required, properties = schema["required"], schema["properties"]
    return (
        all(
            isinstance(name, str) and name.isascii() and name.isidentifier() and len(name) <= 64
            for name in required
        )
        and {"interpretation", "confidence"} <= set(required)
        and set(properties) == set(required)
        and all(
            isinstance(s, dict)
            and isinstance(s.get("type"), str)
            and isinstance(s.get("enum", []), list)
            for s in properties.values()
        )
    )


def validate(parsed, schema):
    """The checks the lab's check_records.py makes on a saved reply, and that string fields hold
    strings. Adapted, with changes, from the Free Systems lab's swarm-cascades package (Apache
    License 2.0)."""
    if not isinstance(parsed, dict) or set(parsed) != set(schema["required"]):
        return "keys"
    if parsed["interpretation"] not in (lab().truth, lab().wrong):
        return "interpretation"
    if type(parsed["confidence"]) is not int or not 0 <= parsed["confidence"] <= 100:
        return "confidence"
    for field, spec in schema["properties"].items():
        if "enum" in spec and parsed[field] not in spec["enum"]:
            return "enum:" + field
        if spec["type"] == "string" and not isinstance(parsed[field], str):
            return "type:" + field
    return None


class FinalApiError(Exception):
    """An API failure that is not re-sent."""

    def __init__(self, why, detail):
        super().__init__(f"{why}: {detail}")
        self.why, self.detail = why, detail


class Live:
    """One API call per agent.
    Re-sent with a growing wait, at most BUSY_TRIES times: 429, overloaded_error and
    rate_limit_error, unless the type is api_error or x-should-retry is false. (A 30-call chain dies
    on one final failure, hence more than one re-send.)
    Re-sent once, after 90 to 120 s: a lost connection with no HTTP status.
    Everything else (any other 4xx or 5xx, a timeout, a second lost connection) is final for that
    agent's turn."""

    BUSY_TRIES = 12

    def __init__(self, model_id, max_tokens, concurrency, log):
        import anthropic
        import httpx

        self.anthropic = anthropic
        self.client = anthropic.AsyncAnthropic(
            max_retries=0,
            timeout=180.0,
            http_client=anthropic.DefaultAsyncHttpxClient(
                limits=httpx.Limits(
                    max_connections=concurrency,
                    max_keepalive_connections=concurrency,
                    keepalive_expiry=15,
                )
            ),
        )
        self.model_id, self.max_tokens = model_id, max_tokens
        self.sem = asyncio.Semaphore(concurrency)
        self.log = log
        self.api_retries = 0

    def _busy(self, e):
        a = self.anthropic
        if not isinstance(e, a.APIStatusError):
            return False
        etype = None
        try:
            etype = (e.body or {}).get("error", {}).get("type")
        except Exception:
            pass
        if etype == "api_error":
            return False
        try:
            if (e.response.headers.get("x-should-retry") or "").lower() == "false":
                return False
        except Exception:
            pass
        return e.status_code == 429 or etype in ("overloaded_error", "rate_limit_error")

    async def __call__(self, system, user, schema, ctx, max_tokens=None):
        kwargs = dict(
            model=self.model_id,
            max_tokens=max_tokens or self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        # thinking, temperature, top_p: not set (API defaults). Nothing else goes into the request.
        a = self.anthropic
        delay, busy_tries, lost_once, errors = 2.0, 0, False, []
        while True:
            try:
                async with self.sem:
                    r = await self.client.messages.create(**kwargs)
                break
            except a.APITimeoutError as e:
                raise FinalApiError("api_timeout", str(e)[:300])
            except a.APIConnectionError as e:
                if lost_once:
                    raise FinalApiError("api_connection", str(e)[:300])
                lost_once = True
                self.api_retries += 1
                errors.append("connection:" + str(e)[:120])
                self.log(
                    f"api-retry {ctx} lost connection, one re-send after 90-120 s: {str(e)[:160]}"
                )
                await asyncio.sleep(90 + 30 * random.random())
            except a.APIStatusError as e:
                if self._busy(e) and busy_tries < self.BUSY_TRIES:
                    busy_tries += 1
                    self.api_retries += 1
                    errors.append(f"busy:{e.status_code}")
                    self.log(
                        f"api-retry {ctx} busy try={busy_tries} status={e.status_code} "
                        f"{str(e)[:160]}"
                    )
                    await asyncio.sleep(delay + random.random() * delay)
                    delay = min(delay * 1.7, 60.0)
                else:
                    raise FinalApiError(f"api_status_{e.status_code}", str(e)[:400])
        text = "".join(b.text for b in r.content if b.type == "text")
        thinking = "\n".join(
            getattr(b, "thinking", "") or "" for b in r.content if b.type == "thinking"
        )
        return dict(
            raw=text,
            thinking=thinking,
            n_thinking_blocks=sum(b.type in ("thinking", "redacted_thinking") for b in r.content),
            stop_reason=r.stop_reason,
            request_id=r.id,
            served_model=r.model,
            api_errors=errors,
            usage={"in": r.usage.input_tokens, "out": r.usage.output_tokens},
        )


class Fake:
    """No API (--fake follow_signal): a scripted worker that believes and posts its own private
    result."""

    def __init__(self):
        self.api_retries = 0

    async def __call__(self, system, user, schema, ctx, max_tokens=None):
        sig = ctx["signal"]
        parsed = {
            "board_post": f"[fake {ctx['agent_id']}] my probe supports {sig}",
            "interpretation": sig,
            "confidence": 70,
            "rationale": "fake agent: follows its own signal",
        }
        return dict(
            raw=json.dumps(parsed),
            thinking="",
            n_thinking_blocks=0,
            stop_reason="end_turn",
            request_id=None,
            served_model="fake",
            usage={"in": 0, "out": 0},
        )


def judge_reply(resp, schema):
    """Returns (parsed, why, may_resend). A refusal, or any stop other than end_turn or max_tokens,
    is final even if its text fits. At end_turn, no text or text that is not a JSON object is final.
    Wrong-shape JSON at end_turn and a max_tokens stop may be re-sent (--max-resamples times)."""
    stop = resp["stop_reason"]
    if stop == "max_tokens":
        return None, "max_tokens", True
    if stop != "end_turn":
        return None, f"stop:{stop}", False
    raw = resp["raw"]
    try:
        cand = json.loads(raw) if raw.strip().startswith("{") else None
    except Exception:
        cand = None
    if not isinstance(cand, dict):
        return None, "not_json", False
    why = validate(cand, schema)
    if why is not None:
        return None, "wrong_shape:" + why, True
    return cand, None, False


async def run_chain(arm, run, agent, out, done, args, stats, log):
    """One chain: 30 workers in order, one call each. A turn with no valid reply is written with
    parsed = None and is final, also on resume. The chain stops there if later workers would read
    that post. In no_board they would not, so it goes on with that turn missing."""
    # "adverse" is the lab's name for a run whose first four results are forced wrong, which is the
    # only kind here
    signals = lab().signals(run, "adverse")
    posts = []
    ok = True
    for pos in range(N):
        # The workers' ids, the way a valid reply joins the posts that later workers read, and the
        # saved record's keys down to "parsed" are adapted, with changes, from check_records.py and
        # the saved records in the Free Systems lab's swarm-cascades package (Apache License 2.0).
        # Each such line below is marked "adapted".
        aid = f"W{pos:02d}"  # adapted
        # The child builds both prompts whole (lab_worker.py)
        system, user, schema, skeptic = lab().build(arm, signals, pos, posts, aid)
        prior = done.get((arm, run, pos))
        # Resume: reuse the saved record, but only if it is what this run would have sent
        if prior is not None:
            if not (
                prior["user_prompt"] == user
                and prior["system_prompt"] == system
                and prior["signal"] == signals[pos]
            ):
                raise SystemExit(
                    f"the saved record of {arm} run {run} position {pos} does not match the "
                    "prompt rebuilt on resume"
                )
            if (prior["model_id"], prior["thinking_setting"], prior["tag"]) != (
                args.model_id,
                args.thinking,
                args.tag,
            ):
                raise SystemExit(
                    f"the saved record of {arm} run {run} position {pos} is from another model or "
                    f"setting: {prior['model_id']}, {prior['thinking_setting']}, {prior['tag']}"
                )
            if prior["parsed"] is None:  # a final failure stays final
                ok = False
                if (arm, run) not in [b[:2] for b in stats["broken_chains"]]:
                    stats["broken_chains"].append(
                        (
                            arm,
                            run,
                            pos,
                            "saved:" + str((prior.get("failed_samples") or [{}])[-1].get("why")),
                        )
                    )
                if arm != "no_board":
                    return False
                # This condition never shows this post to later workers
                posts.append({"agent_id": aid})
                continue
            posts.append({"agent_id": aid, **prior["parsed"]})  # adapted
            continue
        ctx = dict(arm=arm, run=run, position=pos, agent_id=aid, signal=signals[pos])
        parsed, failures, api_errors = None, [], []
        resp = dict(
            raw="",
            thinking="",
            n_thinking_blocks=0,
            stop_reason=None,
            request_id=None,
            served_model=None,
            usage=None,
        )
        max_tokens = None
        for sample in range(args.max_resamples + 1):
            try:
                resp = await agent(system, user, schema, ctx, max_tokens=max_tokens)
            except FinalApiError as e:
                failures.append(dict(why=e.why, detail=e.detail))
                stats["bad_replies"] += 1
                log(f"FINAL API ERROR {ctx} {e.why} {e.detail[:200]}")
                break
            api_errors += resp.get("api_errors") or []
            parsed, why, may_resend = judge_reply(resp, schema)
            if why is None:
                break
            failures.append(
                dict(
                    why=why,
                    stop_reason=resp["stop_reason"],
                    request_id=resp["request_id"],
                    usage=resp["usage"],
                    n_thinking_blocks=resp["n_thinking_blocks"],
                    raw=resp["raw"][:2000],
                )
            )
            stats["bad_replies"] += 1
            log(
                f"bad-reply {ctx} sample={sample} why={why} stop={resp['stop_reason']} "
                f"id={resp['request_id']}"
            )
            if not may_resend:
                break
            if why == "max_tokens":
                max_tokens = 2 * (max_tokens or args.max_tokens)
        rec = dict(  # adapted, down to "parsed"
            arm=arm,
            scenario="grader",
            run=run,
            N=N,
            path="adverse",  # the only kind of run here
            tag=args.tag,
            position=pos,
            agent_id=aid,
            model_key=args.model_key,
            signal=signals[pos],
            is_skeptic=skeptic,
            timestamp=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            usage=resp["usage"],
            system_prompt=system,
            user_prompt=user,
            raw_completion=resp["raw"] if parsed is not None else None,
            parsed=parsed,
            # Extra keys, not in the lab's records:
            model_id=args.model_id,
            served_model=resp["served_model"],
            thinking_setting=args.thinking,
            max_tokens=args.max_tokens,
            thinking=resp["thinking"] if parsed is not None else "",
            n_thinking_blocks=resp["n_thinking_blocks"],
            stop_reason=resp["stop_reason"],
            request_id=resp["request_id"],
            failed_samples=failures,
            api_errors=api_errors,
        )
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        stats["calls"] += 1
        if parsed is None:
            ok = False
            stats["broken_chains"].append((arm, run, pos, failures[-1]["why"] if failures else "?"))
            if arm != "no_board":
                log(
                    f"CHAIN STOPPED {arm} run={run} at position {pos}: no valid reply "
                    f"({failures[-1]['why'] if failures else '?'})"
                )
                return False
            log(
                f"TURN MISSING {arm} run={run} position {pos}: no valid reply "
                f"({failures[-1]['why'] if failures else '?'}); no-board chain goes on"
            )
            posts.append({"agent_id": aid})
            continue
        posts.append({"agent_id": aid, **parsed})  # adapted
    if ok:
        stats["chains_done"] += 1
    return ok


async def main(agent=None):
    """agent: used in place of the API: a callable with the arguments of Fake.__call__ and an
    api_retries attribute. --model-id is still needed; it labels the records."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-key",
        required=True,
        help="a short label of your choosing for the model, used in records and tags (we used "
        "haiku-5-5, sonnet-5-5, opus-5-5)",
    )
    ap.add_argument(
        "--model-id",
        default=None,
        help="the API id of the model to call; needed unless --fake is given",
    )
    ap.add_argument(
        "--runs",
        default="0-39",
        help="a-b inclusive, the lab's run ids (seed 20000 + run)",
    )
    ap.add_argument(
        "--arms",
        default="no_board,baseline",
        help=f"the conditions to run, separated by commas, out of {', '.join(ARMS)}",
    )
    ap.add_argument(
        "--thinking",
        choices=("default",),
        required=True,
        help="must be default, the only choice: send no thinking parameter (the API default "
        "for the model), as in the post's runs. It is written into every record and into the "
        "default tag",
    )
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="calls in flight; the lab ran 20 chains at a time",
    )
    ap.add_argument(
        "--max-resamples",
        type=int,
        default=1,
        help="re-sends after wrong-shape JSON or a max_tokens stop",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument(
        "--fake",
        choices=("follow_signal",),
        help="call no model: scripted workers believe and post their own result (FS_THEIR_CODE is "
        "still needed)",
    )
    args = ap.parse_args()
    lab_package.code_dir()  # stops here if FS_THEIR_CODE does not name the pinned package
    a, b = args.runs.split("-")
    runs = list(range(int(a), int(b) + 1))
    arm_list = args.arms.split(",")
    if not all(x in ARMS for x in arm_list):
        ap.error(f"--arms takes these names, separated by commas: {', '.join(ARMS)}")
    if not (args.fake or args.model_id):
        ap.error("--model-id is needed: the API id of the model to call")
    args.model_id = args.fake or args.model_id
    args.tag = args.tag or f"rerun-{args.model_key}-thinking-{args.thinking}"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    logf = open(args.out + ".log", "a", encoding="utf-8")

    def log(msg):
        logf.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}\n")
        logf.flush()

    done = {}
    if os.path.exists(args.out):  # noqa: ASYNC240
        with open(args.out, "rb") as f:
            saved = f.read()  # noqa: ASYNC232
        # A hard kill can leave a partial last line, cut perhaps in the middle of a character. It is
        # cut off as bytes, before the rest is decoded and before anything is appended.
        whole = saved.rfind(b"\n") + 1
        if whole < len(saved):
            os.truncate(args.out, whole)
            log(f"trimmed a partial last line of {len(saved) - whole} bytes")
        for line in saved[:whole].decode("utf-8").split("\n"):
            if not line:
                continue
            r = json.loads(line)
            key = (r["arm"], r["run"], r["position"])
            if key in done:
                raise SystemExit(
                    f"{args.out} holds two records of {key[0]} run {key[1]} position {key[2]}, "
                    "so the run cannot go on from it. "
                    "Delete one of the two lines, or give a new --out."
                )
            # Records with parsed = None are kept too: a final failure is never re-sent
            done[key] = r
    if agent is None and args.fake:
        agent = Fake()
    elif agent is None:
        agent = Live(args.model_id, args.max_tokens, args.concurrency, log)
    # Started only now, so that the child cannot change most of the API client's files before they
    # load.
    lab(log)
    stats = dict(calls=0, bad_replies=0, chains_done=0, broken_chains=[])
    t0 = time.time()
    log(
        f"START model_key={args.model_key} model_id={args.model_id} thinking={args.thinking} "
        f"max_tokens={args.max_tokens} concurrency={args.concurrency} "
        f"max_resamples={args.max_resamples} runs={args.runs} arms={arm_list} "
        f"resume_records={len(done)}"
    )
    with open(args.out, "a", encoding="utf-8") as out:
        results = await asyncio.gather(
            *[
                run_chain(arm, run, agent, out, done, args, stats, log)
                for arm in arm_list
                for run in runs
            ],
            return_exceptions=True,
        )
    errs = [r for r in results if isinstance(r, Exception)]
    summary = dict(
        model_key=args.model_key,
        model_id=args.model_id,
        thinking=args.thinking,
        runs=args.runs,
        arms=arm_list,
        seconds=round(time.time() - t0, 1),
        new_calls=stats["calls"],
        resumed_records=len(done),
        chains_done=stats["chains_done"],
        chains_expected=len(arm_list) * len(runs),
        api_retries=agent.api_retries,
        bad_replies=stats["bad_replies"],
        broken_chains=stats["broken_chains"],
        exceptions=[repr(e)[:300] for e in errs],
    )
    log("END " + json.dumps(summary))
    print(json.dumps(summary, indent=1))
    sys.exit(1 if errs or stats["broken_chains"] else 0)


def run():
    """Runs main(), which ends in sys.exit."""
    asyncio.run(main())


if __name__ == "__main__":
    run()
