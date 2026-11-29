# Train and evaluate the 2–9 player PPO proof of concept

## 1. Activate the environment and validate the rules

```bash
cd /Users/qxd/Programming/bluffbot/ppo_proof_of_concept_archive
source .venv/bin/activate
python -m pytest tests/test_multiplayer.py -q
python -m pytest -q
```

The dedicated rule gate has 118 parameterized cases. The full suite has 216
cases, including the original heads-up regressions and a complete multiplayer
self-play/save/reload/evaluation test. Rule checks run before the multiplayer
training integration checks. Known-card tests verify exact payouts, not just
chip conservation.

Coverage includes every table size's action order and learner rotation;
unequal-stack side pots with distinct eligible winners across 3–9 players;
folded players who would otherwise have the strongest hand; unmatched returns;
all-in blind posting and hands ending before the learner acts; single and
cumulative short raises; tied pots with one or two leftover chips; seeded
random legal hands; and hidden-card/future-deck perturbations.

The engine remains PokerKit. Blinds, betting, dealing requirements, pot
eligibility, and hand rankings come from it. Payout pushing/pulling is advanced
explicitly. `settlement.py` corrects PokerKit 0.7.7's allocation of multiple
leftover chips to one tied winner: the wrapper splits as evenly as possible,
giving one extra chip to each next eligible winner clockwise after the button.
See the [Poker TDA odd-chip rule](https://www.pokertda.com/view-poker-tda-rules/)
and the regression tests for the exact chosen integer-chip convention.

## 2. Train a fresh multiplayer model

```bash
python -m ppo_poc.train --decisions 1000000 --seed 29 --players 2 3 4 5 6 7 8 9 --session-hands 90 --self-play --checkpoint-interval 50000 --checkpoint-probability 0.5 --max-checkpoints 8 --output runs/multiplayer_seed29
```

- `--players` lists all allowed table sizes. The default is still two players
  for backward compatibility, so include this argument for the complete model.
- A table size stays fixed for `--session-hands` hands. A seeded shuffled cycle
  visits each requested size once per cycle, balancing sessions across sizes.
  Hand counts can differ slightly when the decision budget ends mid-session;
  decision counts need not be equal because hands at different sizes differ.
- The learner rotates through every canonical seat independently for each size,
  which rotates the button/blinds relative to the learner. Only its own cards
  and public information enter its observation. Input dimensions remain 544.
- Each non-learner seat samples its own fixed opponent for the hand. After
  warmup, checkpoint probability is **per opponent seat**, so a nine-player hand
  is more likely than a heads-up hand to contain at least one checkpoint.
- Snapshots remain frozen and the latest eight are active. Files and the
  manifest are retained even after snapshots leave the active pool.
- Stacks reset to 200 chips per player each hand. Reward includes blinds and
  equals net learner profit divided by two. If the learner folds, the other
  players finish the hand internally. If no learner action is required, a
  forced acknowledgement returns that hand's reward without counting a decision.

Use an unused run directory. To reproduce the original scripted-only control,
omit `--self-play` while keeping other settings and evaluation seeds matched.

## 3. Validate on fixed sessions, separately by player count

Start with a manageable comparison:

```bash
python -m ppo_poc.evaluate runs/multiplayer_seed29/untrained.zip runs/multiplayer_seed29/trained.zip --players 2 3 4 5 6 7 8 9 --sessions 5 --hands 500 --seed 2000 --progress --output runs/multiplayer_seed29/evaluation.json
```

This plays **240,000 total hands**: eight sizes × six default opponent types ×
five sessions × 500 hands × two policies. The default six types match the
existing heads-up benchmark. Results are separate for every size and opponent;
they are never combined into a single cross-size win rate. Every session uses
a fixed table size, alternating/rotating all learner positions.

For an additional heterogeneous validation composition, explicitly include it:

```bash
python -m ppo_poc.evaluate runs/multiplayer_seed29/untrained.zip runs/multiplayer_seed29/trained.zip --players 2 3 4 5 6 7 8 9 --opponents heldout_passive heldout_aggressive heldout_mixture --sessions 5 --hands 500 --seed 2000 --progress --output runs/multiplayer_seed29/evaluation_heldout.json
```

`heldout_mixture` samples each opponent seat from 50% passive (call probability
0.65), 30% aggressive (raise probability 0.9), and 20% tight. This distribution
is excluded from the scripted training mixture. These are still deliberately
simple bot families, not an independent strong poker benchmark.

For the larger protocol used in the earlier experiments, change to
`--sessions 50 --hands 1000` and choose a new output filename. Across all eight
sizes and six default opponents, that is **4,800,000 hands**, not the old
600,000-hand heads-up workload. Measure runtime with a small run first.

Evaluation samples masked actions and reports BB/100, per-session uncertainty,
paired initial-versus-trained differences, action/bet frequencies, and position
totals. A policy selecting an illegal action fails the run. JSON also includes
position counts by distance clockwise from the button. Old heads-up policies
still load because dimensions match, but that does not establish multiplayer
competence; train a fresh all-size policy for this experiment.

Reserve a separate final test, for example session seed 10000, and do not use it
to tune settings or choose snapshots. Repeat training with additional seeds to
check that improvements persist. The first success criterion remains legal
complete hands, successful save/reload, and repeatable benchmark improvement
with results reported separately for every player count.

## 4. View the results in Jupyter

```bash
jupyter notebook
```

Open `notebooks/training_experiments.ipynb`, select the repository's `.venv`
kernel, and set:

```python
RUN_NEW_TRAINING = False
RUN_EVALUATION = False
EXISTING_RUN = "multiplayer_seed29"
EVALUATION_FILE = "evaluation.json"
VIEW_PLAYER_COUNT = 6
```

Run all cells. Change `VIEW_PLAYER_COUNT` to inspect each table size; all
evaluation charts use the same filter. The full result table retains the
player-count column, and training summaries show coverage by size. Restart the
kernel after changing Python modules. The configuration dictionaries now accept
`player_counts` and `session_hands` for new notebook experiments.

## Executed implementation diagnostic

`runs/multiplayer_smoke_seed29` is a short integration diagnostic, not the
one-million-decision quality experiment. It used 10,000 requested decisions,
nine-hand sessions, every table size, and 1,000-decision checkpoint intervals.
It completed 10,215 learner decisions and 8,407 hands, saved/reloaded the model,
and recorded training exposure at all eight sizes. Its evaluation compares
both saved policies on check/call and held-out mixture tables at every size,
with two sessions of 25 hands (1,600 hands total). Use its results to inspect
the pipeline; the short budget does not establish a strong strategy.
