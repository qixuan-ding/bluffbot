# Scripted-opponent seed review and checkpoint self-play

![Trained checkpoint performance](seed-comparison.png)

## Existing five training runs

All five runs used 100,000 requested learner decisions, a uniform four-bot mixture, separate 128–128 actor/critic networks, learning rate 0.0003, 256-step rollouts, batch size 64, 10 PPO epochs, gamma 1, GAE lambda 0.95, clipping 0.2, and no entropy bonus. Training seeds were 24–28. Each policy was evaluated against six opponents with 50 sessions of 1,000 hands: 300,000 hands per policy and 600,000 per run.

| Run | Training seed | Evaluation seed range | Untrained mean | Trained mean | Change |
|---|---:|---|---:|---:|---:|
| test_1 | 24 | 1000–1049 | -162.25 | 136.99 | +299.24 |
| test_2 | 25 | 1001–1050 | -167.30 | 88.67 | +255.98 |
| test_3 | 26 | 1002–1051 | -162.19 | 41.96 | +204.15 |
| test_4 | 27 | 1003–1052 | -168.16 | 154.81 | +322.98 |
| test_5 | 28 | 1004–1053 | -166.83 | 132.38 | +299.21 |

All profit figures are BB/100. The mean gives each of the six opponent types equal weight; it is a benchmark summary, not expected performance against an unspecified real table.

| Opponent | Mean trained BB/100 across five runs | Range across training seeds | Runs with paired improvement interval above zero |
|---|---:|---|---:|
| random | 725.30 | 365.39 to 940.23 | 5/5 |
| check_call | 9.47 | -16.94 to 27.73 | 0/5 |
| tight | -273.52 | -358.74 to -192.98 | 3/5 |
| aggressive | 24.15 | 2.24 to 39.82 | 5/5 |
| heldout_passive | 148.69 | 54.55 to 217.26 | 3/5 |
| heldout_aggressive | 31.70 | 20.81 to 43.58 | 5/5 |

### Findings

- All five saved runs reloaded successfully and all reported evaluation illegal-action rates were zero.
- Improvement over the initial policy is consistent against random, aggressive, and heldout-aggressive opponents.
- Every trained policy still loses against tight: this is the clearest shared weakness.
- Check/call performance shows no clear paired improvement in any run. Heldout-passive improvement is supported in three of five runs.
- The equal-weight trained benchmark means vary from 41.96 to 154.81 BB/100, showing meaningful training-seed variability.
- Evaluation starts 1000–1004 with 50 consecutive sessions overlap heavily: there are only 54 distinct session seeds. Do not treat these reports as 250 fully independent session seeds, or pool their confidence intervals as independent evidence. Summaries above retain each trained model as its own replication unit.
- The two heldout probability variants belong to the same scripted bot families; they are not a separate final poker test set.

## Matched checkpoint self-play experiment

`runs/test_6_selfplay` matches test_1: training seed 24, the same 100,000-decision target and PPO/network settings, and evaluation seed 1000 with 50 × 1,000 hands against all six opponents. Seed 24 was selected as the first baseline, not the best-performing seed. The completed-rollout decision count may differ because opponents change hand length.

The added treatment is checkpoint self-play: scripted warmup until the first approximately 10,000-decision snapshot; then a 50% historical-checkpoint branch and a 50% scripted branch. Both branches sample uniformly internally. Snapshots follow completed PPO updates; the latest eight remain active while all snapshot files are retained. The selected opponent stays fixed for its whole hand, even across pool changes. Frozen policies receive only their own observation/mask and use a separate seeded RNG.

Completed **100,146 learner decisions** over **41,522 hands**; **17,868 completed hands** faced checkpoints. Saved **10 snapshots**, retaining **8 active**. The final saved snapshot has no subsequent training time and need not have been faced.

| Opponent | test_1 scripted | Self-play trained | Difference vs test_1 | Self-play 95% session interval |
|---|---:|---:|---:|---|
| random | 836.29 | 675.06 | -161.23 | [604.22, 749.05] |
| check_call | 10.95 | 33.17 | +22.22 | [-31.56, 94.42] |
| tight | -309.76 | -381.98 | -72.21 | [-411.64, -352.64] |
| aggressive | 39.82 | 37.76 | -2.06 | [-33.75, 107.56] |
| heldout_passive | 215.10 | 208.53 | -6.56 | [153.99, 261.28] |
| heldout_aggressive | 29.53 | 36.13 | +6.59 | [-36.11, 105.99] |

Equal-weight mean: test_1 **136.99**; self-play **101.45 BB/100** (-35.54). This is one matched training seed, not proof that self-play generally improves training.

All self-play evaluation illegal-action rates: **0**. Full session samples, action frequencies, position results, and the initial-vs-trained comparison are saved in `runs/test_6_selfplay/evaluation.json`.

### Matched differences against the scripted-only baseline

These intervals resample the 50 paired session differences, using the same seeds. They describe evaluation variation for these two saved policies, not variation across self-play training seeds.

| Opponent | Self-play minus scripted BB/100 | 95% paired session interval |
|---|---:|---|
| random | -161.23 | [-239.39, -82.63] |
| check_call | +22.22 | [-25.90, +67.97] |
| tight | -72.21 | [-86.13, -58.42] |
| aggressive | -2.06 | [-11.85, +7.87] |
| heldout_passive | -6.56 | [-48.31, +35.46] |
| heldout_aggressive | +6.59 | [-2.13, +16.20] |

Equal-weight paired mean change: **-35.54 BB/100**, 95% session-bootstrap interval **[-51.77, -19.10]**. Each resampled session retains all six opponent results together.

### Outcome

This first 50% checkpoint self-play configuration did not outperform its matched scripted-only control at the same decision budget. Losses increased against tight, and profit declined against random; their paired intervals exclude zero. The other four paired differences remain inconclusive. The new policy still improves over its untrained start on several opponents, but that is a different comparison. Repeat matched training seeds before making a general claim about self-play. Do not promote this checkpoint as the stronger benchmark model.

The full untrained evaluation exactly reproduced test_1, and initial network weights were verified identical. This supports the intended matched-control comparison. All 93 tests passed, including frozen-weight independence, global-RNG isolation, masked sampling, fixed opponents within a hand, pool eviction, and a saved/reloaded self-play training/evaluation loop.

## View and reproduce

In `notebooks/training_experiments.ipynb`, use:

```python
RUN_NEW_TRAINING = False
RUN_EVALUATION = False
EXISTING_RUN = "test_6_selfplay"
EVALUATION_FILE = "evaluation.json"
```

Run the settings cell and all cells below it, or restart the kernel and run all cells. For another self-play run, enable `TRAINING_CONFIG["self_play"]` and choose a new experiment label.

The next scientific check is repeating this treatment on more of the existing training seeds with matching evaluation seed ranges. Do not choose a checkpoint based on the final test set. Checkpoint self-play remains heads-up; the plan’s multiplayer work is still outstanding.
