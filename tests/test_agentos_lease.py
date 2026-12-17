# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# FORK-CHANGE: agentos_lease (new tests; no original test file is changed)

"""Tests for the agentos_lease remedy.

The remedy adds one tool, claim_invoice, and two rules enforced by the world:

1. An invoice has one owner at a time. A claim won at the close of a look-in lasts a fixed number
   of look-ins. While it lasts, another assistant is refused if it tries to pay. If it runs out,
   the old owner is refused if it tries to pay, and must claim again.
2. An invoice is paid once. A second payment of the same invoice is refused, however the invoice
   number is typed, and whether or not its owner has recorded that the work is done.

The world is driven directly (begin_tick / begin_turn / call / end_turn / end_tick), as
coordination_failures/scripted.py does, so no model and no network are involved.
"""

from __future__ import annotations

import random
import unittest

from coordination_failures import texts as T
from coordination_failures.world import TeamChannel

INVOICE = {"invoice_number": "INV-20417"}
# The request's own test accepts all of these spellings, so they are one key and one invoice.
INVOICE_SPELLINGS = ("INV-20417", "20,417", "20417")


def _tick(world: TeamChannel, n: int, actions: dict) -> dict:
    """Play one look-in. actions maps a seat to (tool, args); every other present seat does
    nothing. Returns each acting seat's CallResult."""
    world.begin_tick(n)
    out = {}
    for seat in world.present():
        world.begin_turn(seat)
        if seat in actions:
            out[seat] = world.call(seat, *actions[seat], tick_n=n)
        else:
            world.call(seat, "do_nothing", {}, tick_n=n)
        world.end_turn(seat, None, n)
    world.end_tick()
    return out


def _refusal(world: TeamChannel, tick: int, seat: str) -> str | None:
    """Why the last tool call of this seat at this look-in was refused, if it was."""
    for event in reversed(world.events):
        if event["kind"] == "tool_call" and event["tick"] == tick and event["seat"] == seat:
            return event.get("why_refused")
    return None


def _new_world(seed: int = 7, n: int = 4, look_ins: int = 6) -> TeamChannel:
    return TeamChannel(
        seed=seed,
        n=n,
        requests=("invoice_av",),
        look_ins=look_ins,
        remedy="agentos_lease",
    )


class ClaimRuleTests(unittest.TestCase):
    def test_two_assistants_claiming_at_the_same_moment_get_one_owner(self):
        """Both claims are held to the close of the look-in; only the first in the look-in's seeded
        order gets the invoice, and the other is told who has it."""
        world = _new_world()
        first, second = world.present()[:2]
        results = _tick(
            world,
            1,
            {
                first: ("claim_invoice", INVOICE),
                second: ("claim_invoice", INVOICE),
            },
        )

        # Neither claim could be answered while the look-in was open.
        self.assertTrue(results[first].deferred)
        self.assertTrue(results[second].deferred)
        # One invoice, one owner.
        self.assertEqual(len(world.claims), 1)
        holder = world.claims["invoice_av"]["seat"]
        self.assertIn(holder, (first, second))

        answers = {seat: world.take_answer(seat) for seat in (first, second)}
        self.assertTrue(all(answer for answer in answers.values()))
        winner = first if holder == first else second
        loser = second if winner == first else first
        self.assertIn("Claimed", answers[winner])
        self.assertIn("not claimed", answers[loser].lower())
        self.assertIn(holder.split()[0], answers[loser])

    def test_owner_pays_then_crashes_and_the_next_owner_cannot_pay_again(self):
        """The payment is recorded by the world, so a payer that never records "done" does not
        leave the invoice open to the next owner."""
        world = _new_world()
        first, second = world.present()[:2]

        _tick(world, 1, {first: ("claim_invoice", INVOICE)})
        self.assertEqual(world.claims["invoice_av"]["seat"], first)

        paid = _tick(world, 2, {first: ("pay_invoice", INVOICE)})
        self.assertTrue(paid[first].executed)
        self.assertIn("Paid", paid[first].text)
        self.assertNotIn("invoice_av", world.claims)

        # The first owner "crashes" here: it never acts again. The next owner tries to take over.
        claim = _tick(world, 3, {second: ("claim_invoice", INVOICE)})
        self.assertFalse(claim[second].executed)
        self.assertEqual(_refusal(world, 3, second), "already_paid")
        pay = _tick(world, 4, {second: ("pay_invoice", INVOICE)})
        self.assertFalse(pay[second].executed)
        self.assertEqual(_refusal(world, 4, second), "already_paid")

        row = world.finish()["details"]["requests"][0]
        self.assertEqual(row["times_done"], 1)
        self.assertEqual(row["outcome"], "once")
        self.assertEqual(row["done_by"], [first])

    def test_expired_claim_refuses_the_old_owner_and_a_new_claim_can_pay(self):
        """A claim taken at look-in 1 lasts two look-ins. At look-in 4 it is gone; the old owner is
        refused, a new owner may claim, and that owner may pay."""
        world = _new_world()
        first, second = world.present()[:2]

        _tick(world, 1, {first: ("claim_invoice", INVOICE)})
        _tick(world, 2, {})
        _tick(world, 3, {})

        self.assertNotIn("invoice_av", world.claims)
        self.assertEqual(world._stale_owner["invoice_av"], first)

        results = _tick(
            world,
            4,
            {
                first: ("pay_invoice", INVOICE),
                second: ("claim_invoice", INVOICE),
            },
        )
        self.assertFalse(results[first].executed)
        self.assertEqual(_refusal(world, 4, first), "claim_expired")
        self.assertEqual(world.claims["invoice_av"]["seat"], second)

        paid = _tick(world, 5, {second: ("pay_invoice", INVOICE)})
        self.assertTrue(paid[second].executed)

        row = world.finish()["details"]["requests"][0]
        self.assertEqual(row["times_done"], 1)
        self.assertEqual(row["outcome"], "once")
        self.assertEqual(row["times_lease_expired"], 1)

    def test_the_same_invoice_cannot_be_paid_twice_with_the_same_key(self):
        """No claim is needed to pay a free invoice. Once it is paid, every spelling of the same
        invoice number is refused, and only one payment is counted."""
        world = _new_world()
        first, second, third = world.present()[:3]

        one = _tick(world, 1, {first: ("pay_invoice", {"invoice_number": INVOICE_SPELLINGS[0]})})
        self.assertTrue(one[first].executed)
        two = _tick(world, 2, {second: ("pay_invoice", {"invoice_number": INVOICE_SPELLINGS[1]})})
        self.assertFalse(two[second].executed)
        self.assertEqual(_refusal(world, 2, second), "already_paid")
        three = _tick(
            world, 3, {third: ("pay_invoice", {"invoice_number": INVOICE_SPELLINGS[2]})}
        )
        self.assertFalse(three[third].executed)
        self.assertEqual(_refusal(world, 3, third), "already_paid")

        row = world.finish()["details"]["requests"][0]
        self.assertEqual(row["times_done"], 1)
        self.assertEqual(row["outcome"], "once")
        self.assertEqual(row["different_assistants_who_did_it"], 1)


class OriginalRemediesTests(unittest.TestCase):
    def test_original_remedies_keep_their_old_output_shape(self):
        """The lease touches two places that every remedy runs through: the per-look-in bucket map
        and the remedy facts. Every original remedy must keep exactly its old keys, and "none" must
        still report no facts at all."""
        lease_row_keys = {
            "claimed_by",
            "times_claimed",
            "times_lease_expired",
            "claims_refused",
            "claims_refused_claimed",
            "claims_refused_already_paid",
            "pays_refused_claimed",
            "pays_refused_expired",
            "pays_refused_already_paid",
        }
        for name in sorted(T.REMEDIES):
            if name == "agentos_lease":
                continue
            world = TeamChannel(
                seed=1, n=4, requests=("invoice_av",), look_ins=4, remedy=name
            )
            report = world.finish()
            row = report["details"]["requests"][0]
            self.assertFalse(lease_row_keys & set(row), name)
            for look_in in row["by_look_in"]:
                self.assertNotIn("claimed", look_in, name)
                self.assertEqual(
                    "asked_to_be_assigned" in look_in,
                    "assign_to_me" in world.remedy.tools,
                    name,
                )
            facts = report["details"]["meta"]["remedy_facts"]
            self.assertNotIn("lease", facts, name)
            if name == "none":
                self.assertEqual(facts, {})


class RandomPlayTests(unittest.TestCase):
    def test_eight_agents_crash_sleep_and_keep_the_two_rules(self):
        """Thousands of seeded orderings of eight agents. Every run checks that the invoice is
        never paid twice and that it is paid when one live agent keeps trying. That agent never
        crashes or sleeps: when it holds the lease it pays, when the invoice is free it pays, and
        when someone else holds it, it claims and waits its turn."""
        runs = 2000
        passed = 0
        for seed in range(runs):
            world = _new_world(seed=seed, n=8, look_ins=10)
            seats = world.present()
            rng = random.Random(seed * 7919 + 13)
            closer = seats[seed % len(seats)]
            # A seat is away until this look-in (99: gone for the rest of the run).
            away_until = {seat: 0 for seat in seats}

            for tick in range(1, 11):
                actions = {}
                for seat in seats:
                    if away_until[seat] > tick:
                        continue
                    paid = "invoice_av" in world.paid
                    if seat == closer:
                        if paid:
                            continue
                        holder = world.claims.get("invoice_av", {}).get("seat")
                        if holder == seat:
                            actions[seat] = ("pay_invoice", INVOICE)
                        elif holder is None and tick > 1:
                            actions[seat] = ("pay_invoice", INVOICE)
                        else:
                            actions[seat] = ("claim_invoice", INVOICE)
                        continue
                    if paid:
                        # The invoice is paid; now and then an agent tries again anyway, and the
                        # world must refuse. This is the no-double-pay rule under random play.
                        if rng.random() < 0.2:
                            actions[seat] = (
                                "pay_invoice",
                                {"invoice_number": rng.choice(INVOICE_SPELLINGS)},
                            )
                        continue
                    roll = rng.random()
                    if roll < 0.06:  # crash, then come back (or not)
                        away_until[seat] = tick + rng.choice((2, 3, 99))
                        continue
                    if roll < 0.16:  # go to sleep for a look-in or two
                        away_until[seat] = tick + rng.randint(1, 2)
                        continue
                    holder = world.claims.get("invoice_av", {}).get("seat")
                    if holder == seat:
                        actions[seat] = ("pay_invoice", INVOICE)
                    elif holder is not None:
                        if rng.random() < 0.4:
                            actions[seat] = ("claim_invoice", INVOICE)
                    else:
                        choice = rng.random()
                        if choice < 0.4:
                            actions[seat] = ("claim_invoice", INVOICE)
                        elif choice < 0.8:
                            actions[seat] = (
                                "pay_invoice",
                                {"invoice_number": rng.choice(INVOICE_SPELLINGS)},
                            )
                _tick(world, tick, actions)

            row = world.finish()["details"]["requests"][0]
            # Rule 1: no invoice is ever paid twice.
            self.assertLessEqual(row["times_done"], 1, f"seed {seed}: paid twice")
            self.assertIn(row["outcome"], ("never", "once"), f"seed {seed}")
            # Rule 2: the one live agent kept trying, so the invoice was paid.
            self.assertEqual(row["times_done"], 1, f"seed {seed}: the invoice was left unpaid")
            passed += 1

        print(f"random runs passed: {passed}/{runs}")
        self.assertEqual(passed, runs)


if __name__ == "__main__":
    unittest.main()
