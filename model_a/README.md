# Model A — multiplayer Deep CFR

This folder contains the Deep CFR implementation and its saved runs. It uses
PokerKit with local hand-history encoding and integer-chip settlement.
It implements full four-street Hold’em at 100 BB for 2–9 players. It is research
training infrastructure, not an already trained strong poker model.

## Plan review

The implementation findings and current gates are recorded in [docs/implementation-status.md](docs/implementation-status.md).

The full plan is preserved in [docs/original-training-plan.md](docs/original-training-plan.md).
The earlier PPO proof of concept remains useful for engine tests and comparison;
its automatic opponents, six actions, and 16-action window are unsuitable as the
Deep CFR training interface.

Implemented changes:

- Branchable all-player simulator with the nine-action sizing menu.
- Complete public hand history, explicit side-pot eligibility, position and seat
  state, own cards, public board, and exact candidate amounts.
- Candidate-conditioned neural advantage and average-policy networks with a GRU.
- Frozen synchronous external-sampling collection, signed advantage targets,
  linear iteration weights, bounded uniform reservoirs, and network reinitialization.
- Separate full-support importance-weighted multiplayer strategy averaging;
  [derivation](docs/averaging.md) and exact enumeration test included.
- Per-count jobs and per-role advantage networks, checkpoint/restore, scripted
  evaluation with session confidence intervals, export and table-size routing.
- Exact tabular Kuhn reference, privacy/branching/full-hand tests, and a feasibility pilot.

## Commands

Run these commands from the directory that contains the `model_a/` package.
For a fresh checkout, create the environment and install the dependencies:

```sh
python3.12 -m venv model_a/.venv
model_a/.venv/bin/python -m pip install -r model_a/requirements.txt pytest
```

```sh
model_a/.venv/bin/python -m pytest -q model_a/tests
model_a/.venv/bin/python -m model_a.validate_kuhn --iterations 100 --fit-steps 1000 --output model_a/runs/kuhn.json
model_a/.venv/bin/python -m model_a.pilot --max-nodes 10000 --output model_a/runs/pilot.json
model_a/.venv/bin/python -m model_a.train --config model_a/configs/players_2.json --output model_a/runs/players_2
model_a/.venv/bin/python -m model_a.train --resume model_a/runs/players_2/iteration_00001.pt --output model_a/runs/players_2
model_a/.venv/bin/python -m model_a.evaluate model_a/runs/players_2/iteration_00010.pt --output model_a/runs/evaluation_2.json
model_a/.venv/bin/python -m model_a.export model_a/runs/players_2/iteration_00010.pt model_a/runs/policy_2.pt
```

There is a pilot configuration for every count. These are small starting budgets,
not adequate training prescriptions or promises that traversals fit the budget.
A complete release requires all eight count-specific artifacts. Training always
uses 200-chip stacks; tiny-stack fixtures appear only in tests.

The training iteration limit is an absolute target, including resumed iterations. Use `--iterations 100` to explicitly extend a resumed run to iteration 100.
A checkpoint contains the complete config; resume does not accept a replacement
config. Load training checkpoints only from trusted local runs. Inference exports
contain tensor weights and primitive metadata and use restricted loading.

## Step 1 changes (November 28, 2026)

- **Per-street action menu.** Preflop keeps all nine sizes. Flop, turn and river
  allow fold, check/call, 1/2 pot, pot and all-in (indices 0, 1, 4, 6, 8). Network
  outputs keep nine slots. Constants are `PREFLOP_RAISES` / `POSTFLOP_RAISES` in
  `game.py`. Checkpoint and export schema is now 3; schema-2 files are rejected.
- **Parallel collection.** `model_a/parallel.py` runs traversals and averaging hands
  in spawned worker processes. Seeds are drawn per task in the main process, so a
  round is identical for any `--workers` value (tested). Default: all CPU cores.
  A budget failure in any task still discards the whole round.
- **Compact replay memory.** Reservoirs store float16 observations and targets
  (`CompactObservation`); importance weights stay float64. `recommended_capacity`
  sizes per-reservoir capacity to fit 16 GB with 6 GB reserved for workers and the OS.

```sh
.venv/bin/python -m model_a.train --config model_a/configs/players_6.json --output runs/model_a/players_6 --workers 10
```

## Step 2 and 3 tools (November 28, 2026)

```sh
# Step 2: throughput pilot on this machine; writes measurements and a budget table
.venv/bin/python -m model_a.throughput --counts 2 3 4 5 6 7 8 9 --output runs/model_a/throughput.json
# Step 3: benchmarks for a checkpoint (scripted bots + local best response)
.venv/bin/python -m model_a.benchmark runs/model_a/players_6/iteration_00010.pt --output runs/model_a/bench_6.json
# Heads-up only: add Slumbot hands (needs internet); check connectivity first
.venv/bin/python -m model_a.slumbot --check
.venv/bin/python -m model_a.benchmark runs/model_a/players_2/iteration_00010.pt --output runs/model_a/bench_2.json --slumbot-hands 500
```

- `lbr.py`: local best response (Lisý & Bowling 2017). The multiplayer variant
  (fold equity = everyone folds in turn; one caller) is an approximation.
- `slumbot.py`: Slumbot plays 200 BB heads-up, while Model A trains at 100 BB, so
  Slumbot results are out of distribution until a 200 BB heads-up policy exists.
- `evaluate.py` adds `tight` and `mixture` scripted opponents.
- `configs/players_2_200bb.json` (`stacks_bb: 200`) trains a heads-up policy only for
  the Slumbot benchmark. Release packages reject it; the 100 BB policies are the main line.
- Averaging default is now `averaging: "own"` (no importance weights; see
  [docs/averaging.md](docs/averaging.md)). `average_hands` now counts trajectories per role.

## Important operational behavior

The node limit is a fail-fast guard, not a depth cutoff or leaf-value estimate.
If a traversal exceeds it, discard the round and restart from the last checkpoint.
Never retain only cheap completed traversals from a failed training round: that
would select training data according to traversal cost. Pilots may report them
individually because they are measurements, not training data.

If a role has not generated any samples yet, its strategy remains uniform. Review
per-role counts before treating a checkpoint as a candidate. Failed fitting also
requires restarting from the last checkpoint; do not reuse the mutated trainer.

## Remaining gates before claiming a full strong baseline

- Improve the neural Kuhn learning result to its predeclared acceptance threshold,
  add Leduc learning curves, and repeat across independent seeds. Exact multiplayer
  regret updates are checked on a small public game, not full Hold’em.
- Broaden independent-engine differential checks. Adapter-specific known-card side
  pots, odd chips, and cumulative reopening now have direct regression tests.
- Measure full traversal size distributions and neural throughput on target hardware.
- Measure averaging weight variance/effective sample size. The estimator is correct
  under the documented assumptions but may be inefficient.
- Establish independent strong opponent benchmarks and locked acceptance criteria.
- Run adequate training and held-out evaluation separately for every table size.
- Add off-menu robustness benchmarks, policy-fit diagnostics by street/role,
  multiple independent seeds, release model cards, and card/suit representation ablations. Dependency versions
  and source hashes are already saved with new checkpoints.
- Add parallel collection and batched inference only after the sequential reference
  is accepted. The current implementation is CPU-only and intentionally synchronous.

No multiplayer Nash guarantee is claimed. No decision-time search is implemented.
The CLI produces an evaluated policy only after it is actually trained; neither
passing tests nor successful export establishes expert-level strength.

References: [Deep CFR](https://proceedings.mlr.press/v97/brown19b.html),
[MCCFR](https://proceedings.neurips.cc/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html),
[PokerKit simulation](https://pokerkit.readthedocs.io/en/stable/simulation.html).
