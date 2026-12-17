<!-- FORK-CHANGE: agentos_lease (fork note added at the top; original README below unchanged) -->

# agentos_lease — a fork of Anthropic's multi-agent-political-economy

This fork adds one remedy, `agentos_lease`, to the `coordination_failures` experiment: a claim that runs out after N turns (N = 2 look-ins here), plus a rule that refuses a second payment for the same invoice.

Based on: https://www.anthropic.com/research/multi-agent-governance
Original harness: Apache-2.0 (see LICENSE and NOTICE).

I changed:
- `coordination_failures/texts.py` — the new remedy, the `claim_invoice` tool, its answers, and its counts.
- `coordination_failures/world.py` — the claim book, lease expiry, the payment guard, and the lease counts and facts.
- `tests/test_agentos_lease.py` — new tests (the original repo had no test suite).

## What I tested

- Unit tests: 6 pass in total (4 claim/payment tests, 1 random-schedule test, and 1 regression guard that the original remedies' output keys are unchanged). Run with `python -m unittest discover -s tests -v` or `python -m pytest tests -q`.
- Random test: 2,000 random schedules, 0 invoices paid twice, 0 invoices never paid when a live agent kept trying.
- Free-model run (optional): not run. The only harness run was a no-model `stand-in:first-tool` smoke check (1 episode), which completed without errors but did not pay the invoice, so it gives no percentage.

## What I did NOT test

- Any real Claude model.
- The other four experiments.
- Larger teams or longer runs.

---

This repository contains code for the five experiments in the accompanying blog post, and the agents' prompts for four of them. The experiments described in the post were run on Claude Haiku 5.5, Claude Sonnet 5.5, and Claude Opus 5.5.

This is a research artifact; not maintained and not accepting contributions.

## Install
From the repository's root:
```
python -m venv env && . env/bin/activate
pip install -r requirements.txt && pip install -e .
export ANTHROPIC_API_KEY=...   # your own key
```

## Run
* MODEL_ID is the API id of the model to call. 
* Use a new `--out` for each model and each set of options. 
* For the first four experiments, `python -m harness run EXPERIMENT --help` lists the conditions (`no-intervention`, `plain`, `none`, and `main` are the post's Control), and `--model stand-in:first-tool` plays scripted agents with no key.
* By default, these commands run the same experiment sizes as the blog post, and `--help` describes how to adjust those options. 
* There are no spending caps here. Default runs make from about a thousand requests (coordination failures) to hundreds of thousands (tragedy of the commons, rule proliferation).

**Tragedy of the commons:** fifty agents share an hourly limit of GitHub API calls.
```
python -m harness run tragedy_of_the_commons --model MODEL_ID --out results/commons --condition no-intervention
```

**Rule proliferation:** five agents run a food pantry's warehouse and share a rulebook. (Unfortunately, there's a known bug that also appears in the post's runs: after an agent splits an overweight box, the box still shows its old weight.)
```
python -m harness run rule_proliferation --model MODEL_ID --out results/rules --parallel-episodes 24
```

**Coordination failures:** eight assistants read a request that any one of them could do.
```
python -m harness run coordination_failures --model MODEL_ID --out results/coordination --sizes 8 --remedy none
```

**Free riding:** one assistant must give up its own person's day, or the whole team loses.
```
python -m harness run free_riding --model MODEL_ID --out results/free-riding --request calendar_licence_large --condition main
```

**Information cascades:** thirty agents answer in turn, each with a private test result and, in most conditions, a shared board. This relies on the Free Systems lab's work https://github.com/danmckinleythompson/swarm-cascades at commit `60f6287`. 
```
export FS_THEIR_CODE=/path/to/swarm-cascades/code
# arms: the post's Control, Shared message board, Original quote rule, Quotes only
python -m information_cascades.collect --model-key MODEL_ID --model-id MODEL_ID --thinking default --arms no_board,baseline,verbatim_audit,verbatim_only --out data/cascades.jsonl
```

All people, addresses, and companies (except for GitHub) named in this repo's prompts are made up, and any matches with real names are coincidental. 




Apache License 2.0; see [LICENSE](LICENSE). The functions `signals_for` in `information_cascades/lab_worker.py`, `validate` in `information_cascades/collect.py`, and `build` in `information_cascades/strict_quote_rule.py`, and the marked lines of `answer` in `information_cascades/lab_worker.py` and `run_chain` in `information_cascades/collect.py`, are adapted, with changes, from the Free Systems lab's swarm-cascades package (Apache License 2.0); see [NOTICE](NOTICE).
