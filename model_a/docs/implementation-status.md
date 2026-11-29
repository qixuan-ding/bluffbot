# Implementation status — November 15, 2026

## Current result

The new `model_a/` package implements the sequential Deep CFR pipeline. It has
not yet passed the learning/strength gates for a full strong baseline. Existing
PPO files and pre-existing working-tree edits were left untouched.

## Steps completed

1. Reviewed the existing specification, proof-of-concept plan, training plan, and simulator.
2. Ran 166 existing action/rule/multiplayer tests before integration.
3. Added the all-player branchable adapter and full-history/candidate encoder.
4. Implemented regret collection, neural fitting, bounded reservoirs, multiplayer averaging, resume, evaluation and export.
5. Verified the averaging estimator by exact three-player trajectory enumeration and all-player regret targets against an independently enumerated small game.
6. Added known-card side-pot, odd-chip, reopening, privacy, full-history, checkpoint-continuation, and cross-process command-line regressions.
7. Ran the combined repository suite: **239 tests passed**.
8. Ran full 100 BB, four-street training/fit/save/export/evaluation smoke jobs for every table size.
9. Verified that a package of all eight policies loads and routes by table size.

## Full-stack smoke measurements

Each row is only one iteration, one traversal per role, ten averaging hands,
and ten fitting steps. Evaluation used two tiny sessions. These measurements
prove execution, not strength, adequate coverage, or useful convergence.

| Players | Visited nodes | Training round seconds | Advantage samples seen by role |
|---|---:|---:|---|
| 2 | 9185 | 4.83 | [1040, 609] |
| 3 | 8610 | 4.48 | [1105, 97, 357] |
| 4 | 3029 | 1.64 | [20, 57, 103, 294] |
| 5 | 1589 | 0.90 | [18, 2, 110, 63, 27] |
| 6 | 944 | 0.59 | [41, 2, 11, 23, 1, 19] |
| 7 | 526 | 0.42 | [5, 1, 10, 8, 1, 8, 1] |
| 8 | 943 | 0.78 | [1, 10, 8, 7, 12, 11, 7, 3] |
| 9 | 886 | 0.79 | [1, 2, 10, 7, 8, 7, 3, 1, 8] |

Artifacts are under `model_a/runs/full_stack_smoke/players_N/`: resumable
`iteration_00001.pt`, inference-only `policy.pt`, and `report.json`. These are
ignored local run artifacts, not committed model releases.

## Learning gate: not passed

An exact tabular Kuhn reference passes its value/best-response tests. The neural
diagnostic was run with increasingly larger fitting budgets. At 100 iterations
and 1,000 fitting steps per network, the final exact NashConv was
**0.167624**. The best recorded evaluation was
**0.076625**, but the last three
evaluations were not all below 0.1. One seed was run; three are required.
Do not select the best point after seeing the final-test curve and declare success.

The result demonstrates learning and exposes instability/approximation limits.
It is not sufficient validation for a long Hold’em training campaign. The
reference experiment used the earlier coupled random stream schedule; repeat
the diagnostic on the current separated-stream implementation before accepting
a configuration. Reports are retained under `model_a/runs/neural_kuhn*.json`.

## Practical concerns found

- Full traversals have a wide size distribution. The initial 10,000-node pilot
  aborted one heads-up traversal; a larger budget permitted complete smoke rounds.
  This does not bound future neural-policy traversals.
- Importance-corrected averaging can have poor effective sample size. In the
  current short three-player CLI check, 28 stored visits had an effective sample
  size of about 6.53. Four hands are far too few to set a production budget.
- Early fitting schedules of 20–50 steps are inadequate. Count-specific JSON
  configurations are explicitly pilots, not production training budgets.
- A command-line checkpoint initially serialized classes under `__main__`. This
  was corrected and now has a cross-process regression test.
- Random streams for dealing, action sampling, fitting, and reservoir replacement
  are separated. Checkpoint schema is version 2.

## Next steps, in order

1. Diagnose neural Kuhn instability: log target/fit errors per information set,
   separate advantage-learning error from policy-distillation error, and tune
   capacity and fitting against exact references. Pass the consecutive-evaluation
   criterion on three seeds with the current random streams.
2. Add Leduc learning curves and broader independent-engine rule comparisons.
3. Measure averaging-weight variance over substantially longer pilots; replace
   the estimator with a verified lower-variance scheme if more data is insufficient.
4. Establish per-count coverage, throughput, RAM/disk budgets, and credible held-out
   opponent benchmarks. Optimize inference/collection after correctness gates pass.
5. Set numerical strength/precision criteria before locked tests and launch the
   full eight-count training campaign.
6. Release only after every count passes; include a model card and measured limits.

Acceptance requirements are tracked in `model_a/configs/acceptance.json`.
No expert-level strength, multiplayer Nash convergence, or completed full
training campaign is claimed.
