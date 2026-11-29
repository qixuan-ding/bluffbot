# Bluffbot: PPO proof-of-concept archive

A 2–9 player no-limit Texas Hold'em environment and small feedforward
MaskablePPO experiment. Python 3.12, PokerKit rules, Gymnasium interface,
200-chip stacks, 1/2 blinds, and net chip profit divided by 2 as reward.
Stacks reset every hand. Both scripted training and checkpoint self-play support
all table sizes. `HeadsUpEnv` remains a compatible two-player wrapper around
`PokerEnv`; existing heads-up commands and saved observation dimensions work.

## Scripted opponents

`HeadsUpEnv()` preserves the original check/call opponent. Choose another with
`HeadsUpEnv(opponent="random")`, `"tight"`, `"aggressive"`, or `"mixture"`.
The mixture samples uniformly from the four bots once per hand. Custom bots
provide `choose_action(observation, mask, rng)` and receive their own legal
observation, never the engine state. The environment validates their choices
and executes the shared six-action sizing menu.

For multiplayer, use `PokerEnv(player_count=6, opponent="mixture")`. One bot is
sampled independently for every non-learner seat and stays fixed for the hand.
Use `player_counts=range(2, 10), session_hands=90` to vary table size between
sessions. Shuffled cycles balance sessions across all requested sizes; the
learner rotates through every seat separately for each size.

The tight bot uses a deliberately basic hand-strength score, not estimated
equity. The passive and aggressive bots also accept configurable probabilities
through `CheckCallOpponent(...)` and `AggressiveOpponent(...)`.

If the small-blind opponent folds before the learner acts, the hand is already
settled during `reset()`. The interface exposes one forced `CHECK_CALL`
acknowledgement whose `step()` returns the terminal reward. This executes no
poker action and has `info["learner_acted"] == False`. It preserves every hand,
its profit, and position rotation. Acknowledgements are excluded from poker
decision counts and action frequencies, but included in SB3's interface steps.
The observation mask matches `action_masks()`, including this forced step.

## Run section 5

For historical reproduction, run from this archive directory. Create an
archive-local Python 3.12 environment with the original dependency lock:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
source .venv/bin/activate
.venv/bin/python -m pytest -q
.venv/bin/python -m ppo_poc.train --decisions 10000 --seed 7
```

Training uses the four-bot mixture, dictionary observations, separate two-layer
128-unit policy/value networks, CPU execution, and masked actions. The finite
hand objective uses `gamma=1` so it does not discount profit by hand length.
The decision target rounds up to a complete 256-interface-step rollout.

Each run creates a new directory under `runs/` containing `untrained.zip`,
`trained.zip`, TensorBoard logs, `training_config.json`, and
`training_summary.json`. Use `--output`
to choose a new directory explicitly; existing directories are never reused.
The summary records the seed, dependency versions, actual learner decisions,
completed hands, zero-decision hands, interface steps, and throughput. Training
profit is diagnostic because the policy changes throughout the run.

## Check saved policies

Replace `RUN_DIRECTORY` with the path printed by training:

```bash
.venv/bin/python -m ppo_poc.evaluate RUN_DIRECTORY/untrained.zip RUN_DIRECTORY/trained.zip --sessions 5 --hands 500 --seed 1000 --output RUN_DIRECTORY/evaluation.json
.venv/bin/tensorboard --logdir RUN_DIRECTORY/tensorboard
```

Evaluation reloads the checkpoints and samples masked actions. It reports
BB/100, session results, session-bootstrap 95% intervals, paired checkpoint
differences, action frequencies, exact raise-to amounts in BB, position totals,
and illegal-action rate. Invalid actions fail the evaluation instead of being
silently replaced. The same hand seeds are used for checkpoint comparisons;
deck and opponent random streams are separate.

The default benchmark includes the training bots plus held-out passive and
aggressive probability variants. These are modest diagnostics from the same
bot families, not a strong independent poker benchmark. Small session counts
give preliminary intervals. Keep comparison seeds fixed and reserve separate
seeds/opponents for a later final test; do not tune on that final test.
A successful short run validates the pipeline. Repeatable improvement should
be checked across training seeds and separately for every table size.

## Checkpoint self-play

```bash
python -m ppo_poc.train --decisions 100000 --seed 24 --self-play --checkpoint-interval 10000 --checkpoint-probability 0.5 --max-checkpoints 8 --output runs/my_selfplay_run
python -m ppo_poc.evaluate runs/my_selfplay_run/untrained.zip runs/my_selfplay_run/trained.zip --sessions 50 --hands 1000 --seed 1000 --progress --output runs/my_selfplay_run/evaluation.json
```

Without `--self-play`, training behaves as before. With it, the first interval
uses scripted opponents. Each later opponent seat samples a scripted bot or a frozen
older checkpoint, with a 50% checkpoint probability by default. Both groups are
sampled uniformly internally. The opponent remains fixed for the whole hand,
including when the active pool changes at a rollout boundary during that hand.
Snapshots are saved after complete PPO updates, approximately every requested
number of actual learner decisions. The default active pool retains the latest
eight snapshots, while all snapshot files remain under the run's `checkpoints/`
directory and are listed in `checkpoint_manifest.json`.

Checkpoint weights never train. Loading and sampling them preserves the
learner's global random streams; opponent actions use the separate seeded
opponent generator and the opponent's own observation and legal mask. The run
summary records hands containing checkpoints, checkpoint seats, and opponent-seat
counts, so the
intended mixture can be compared with actual use. Evaluation remains a fixed
scripted benchmark, including the same held-out probability variants as before.

The review of `test_1` through `test_5`, and the matched self-play experiment,
is in `docs/experiments/scripted-vs-selfplay.md`.

The working dependency snapshot is in `requirements.lock.txt`. The exploratory
notebook remains in `notebooks/environment_and_actions.ipynb`.

## Training notebook

Open `notebooks/training_experiments.ipynb` with the repository's `.venv` kernel.
Select a saved run with `EXISTING_RUN`; keep `RUN_NEW_TRAINING` and
`RUN_EVALUATION` disabled to view saved results. One settings cell controls the
network sizes, learning rate, rollout length, batch size, training passes,
discount, advantage estimation, clipping, entropy incentive, and evaluation.
It also exposes the self-play switch, checkpoint interval, checkpoint sampling
probability, and active pool capacity.
Enable the switches to run experiments; each new experiment and evaluation
gets a separate timestamped path.

The notebook plots training progress, PPO diagnostics, checkpoint profit with
session confidence intervals, action choices, raise sizes, and position results.
It also lists saved experiments for comparison. The same parameters are
available as keyword arguments to `ppo_poc.train.train(...)`; existing command
line defaults still work. New runs retain optimizer metrics as well as poker
counters. Older runs with missing diagnostics are labeled explicitly.

## Complete 2–9 player pipeline

See [the multiplayer guide](docs/multiplayer.md) for the rule checks, commands,
evaluation workloads, and compatibility details. Omitting `--players` keeps
the two-player default; supply all eight sizes for the complete model.

```bash
python -m pytest -q
python -m ppo_poc.train --decisions 1000000 --seed 29 --players 2 3 4 5 6 7 8 9 --session-hands 90 --self-play --checkpoint-interval 50000 --output runs/multiplayer_seed29
python -m ppo_poc.evaluate runs/multiplayer_seed29/untrained.zip runs/multiplayer_seed29/trained.zip --players 2 3 4 5 6 7 8 9 --sessions 5 --hands 500 --seed 2000 --progress --output runs/multiplayer_seed29/evaluation.json
```

Evaluation fixes the table size for an entire session and writes a separate
result and paired comparison for every size/opponent combination. Add
`heldout_mixture` to `--opponents` to evaluate a heterogeneous distribution of
opponents excluded from the training mixture. The notebook's `VIEW_PLAYER_COUNT`
filters every evaluation chart to one size; new configuration cells expose
`player_counts` and `session_hands`. Training summaries and TensorBoard logs
also record hands, actual decisions, and profit by table size.

`tests/test_multiplayer.py` validates known-card main/side-pot winners, ties,
odd chips, unmatched returns, folded eligibility, cumulative short raises,
action order, all-in/folded-seat skipping, information isolation, position
rotation, and seeded random hands. Payout pushes/pulls are explicit: a small
settlement adapter corrects PokerKit 0.7.7's multiway tied-pot remainder handling
so each leftover chip goes to the next eligible winner clockwise after the
button. Heads-up action/reward/observation compatibility is covered by the
existing suite.
