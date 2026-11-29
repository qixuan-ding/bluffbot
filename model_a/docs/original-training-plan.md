# Model A: Full Multiplayer Deep CFR Training Plan

Status: Implementation plan; training has not started.

## 1. Decision and intended result

Build Model A using Deep Counterfactual Regret Minimization (Deep CFR), external-sampling traversals, and a finite menu of legal bet sizes. Deliver a frozen, stochastic baseline policy for every table size from two through nine players.

This document is standalone. It does not inherit implementation instructions from other Markdown files. Existing files can remain as historical material.

“Full baseline” means complete four-street no-limit Texas Hold’em, all required table sizes, production inference, reproducible training, and measured strength. It does not mean enumerating every integer bet during training or proving optimal play.

The baseline uses the current hand’s observable information. Opponent-specific adaptation, human-history training, response policies, and confidence blending are separate projects.

The choices below are proposed engineering defaults. Hardware budgets, model capacity, and strength thresholds must be established by measurements before a large run.

## 2. Limits of the approach

- Deep CFR combines sampled counterfactual action comparisons with neural approximation. It is not PPO with a different reward.
- The familiar equilibrium results concern two-player zero-sum games under their stated assumptions. There is no general Nash-convergence guarantee for the proposed three-to-nine-player extension.
- Neural approximation, finite sampling, and a restricted action menu each introduce limitations.
- A low regression loss does not establish strategic strength.
- A trained baseline alone does not reproduce systems that also use decision-time search.
- Strength must be established separately for every player count. Never advertise the artifact as solved poker or proven GTO.

## 3. Fixed game contract

Implement and version the following configuration:

| Item | Initial configuration |
|---|---|
| Variant | No-limit Texas Hold’em, standard 52-card deck |
| Players | 2, 3, 4, 5, 6, 7, 8, or 9 |
| Starting stack | 100 big blinds per player, reset each hand |
| Blinds | Small blind 1 chip; big blind 2 chips |
| Money | Integer chips internally |
| Antes/rake | None |
| Board | One runout; flop, turn, river |
| Button | Rotates among occupied seats |
| Reward | Final chips minus starting chips, divided by 2 |
| Policy memory | Entire permitted current-hand history; no cross-hand adaptation |

Reward includes posted blinds. Each terminal utility vector must sum to zero. Individual losses are bounded by the initial stack, but an individual win can exceed 100 big blinds in a multiway pot.

Freeze exact rules for minimum raises, cumulative short all-ins and reopening, unmatched bets, side pots, showdown, split pots, odd chips, and heads-up action order. Choose and document a recognized rule convention before implementation; do not leave reopening behavior implicit.

## 4. Simulator: build and verify before training

### Required interface

Provide reset, legal-action enumeration, observation, current actor, chance transition, step, terminal detection, utility vector, and deterministic serialization. Support inexpensive state clone or apply/undo for branching traversals.

Keep full internal state separate from each player’s observation. Deal chance outcomes without replacement. Branching must preserve valid conditional deal distributions; do not inadvertently reveal a predealt future board through features or caches.

A traversal may use hidden simulator state to calculate outcomes. A policy evaluation may use only the acting player’s information set.

### Mandatory verification

- Hand evaluator: all hand categories, wheel straights, board-only hands, kickers, ties, and independent evaluator comparisons.
- Betting: minimum opening bets, raise increments, legal checks, short calls, short all-ins, cumulative reopening, and no raising when rights are closed.
- Resolution: unmatched chip returns, folded contributions, multiple side pots, eligibility, odd chips, and all-in runouts.
- Turn order: heads-up and every larger table size, including folded/all-in seats.
- Invariants: chip conservation, distinct cards, nonnegative stacks, legal actor, finite termination, and zero-sum payouts.
- Branching: clone/undo restores complete state and random-generator behavior as specified.
- Differential tests against an independent engine where rules agree; randomized legal-hand tests for every table size.
- Information isolation: changing unrevealed opponent cards or future cards while preserving the visible state leaves policy input and legal candidates unchanged.

Archive failing randomized seeds as regression cases. Do not start expensive training until these checks pass.

## 5. Action space and exact bet semantics

The engine accepts every legal integer amount. The initial learned policy chooses from:

1. Fold, when facing a bet.
2. Check or call, as applicable.
3. Minimum legal bet or raise.
4. Pot fractions: 1/3, 1/2, 3/4, 1, and 1.5.
5. All-in when legal.

For opening bets, apply the fraction to the pot before the action. Facing a bet, let `c` be the additional call amount and `P` the pot before acting. The additional raise above the call is `fraction * (P + c)`. The raise-to amount includes the actor’s existing street contribution, the call, and that increment.

Round deterministically to chips, enforce legal limits and raising rights, and deduplicate resulting actions. An all-in call is a call, not a raise. Short all-in raises require explicit engine treatment. Do not let clipping create duplicate probability mass or illegal raises.

Represent candidates with action type, exact raise-to total, additional chips committed, pot fraction, and all-in flag. Use the same candidate generator in training, evaluation, and deployment.

### Off-menu bets

Preserve exact opponent amounts in observations and recompute legal responses from the real state. Neural input support alone does not demonstrate strength on histories absent from training.

Before release, evaluate against opponents using intermediate sizes, tiny bets, and large overbets. If failures are material, expand the common training menu and retrain. Record that this changes the trained game. Optional mixed-action-space training is a separate algorithm change requiring an estimator review; do not silently inject scripted off-policy actions into CFR traversals.

## 6. Information-set representation

Encode only information available before the decision:

- Own hole cards and revealed board, including rank and suit relationships.
- Street, table size, number still active, and number able to bet.
- Button-relative and actor-relative position.
- Every occupied player’s stack, total contribution, street contribution, folded/all-in state, and raising rights.
- Pot and side-pot amounts and eligibility, call amount, and legal bounds.
- Complete public action sequence, including actor, street, type, and exact amount.
- Candidate action features and legality mask.

Use separate masks for unused, folded, and all-in seats. Normalize continuous monetary features in big blinds and pot fractions while retaining exact chip distinctions through suitable numeric features.

Start with card embeddings, a seat encoder, and a sequence encoder for action history. Preserve the full history; do not silently truncate it or merge strategically distinct information sets. A recurrent encoder or masked Transformer is an implementation choice to benchmark.

Apply suit permutations consistently to hole cards and board if using augmentation. Do not freely permute seats: position and action order have strategic meaning.

## 7. Model organization

Start with separate training jobs and artifacts for each player count. Package them behind one inference interface that routes by table size. This meets the full 2–9 requirement while isolating training distributions and failures.

For each table size `N`, begin with:

- One advantage network and advantage reservoir per button-relative player role: `N` of each.
- One average-strategy network conditioned on player role, with appropriately balanced storage and sampling.
- A common feature schema and candidate-action interface.

This produces 44 advantage networks across all eight table sizes. Do not keep every network resident on an accelerator unless memory permits; jobs can run separately. Sharing advantage parameters across roles or counts is a later optimization requiring evidence that it preserves performance.

Advantage heads output signed values for candidate actions. Policy heads output masked logits. Both consume candidate features, rather than assuming that a fixed output index always means the same chip amount.

Select capacity through a pilot sweep. Compare regression fit, policy quality, memory, and traversal throughput; do not choose the largest network by default.

## 8. Deep CFR algorithm contract

Implement a documented multiplayer extension of external-sampling Deep CFR. Keep a tabular small-game implementation as the reference.

### Regret matching

At information set `I`, take the positive part of predicted advantage values. Normalize over legal actions. If all are nonpositive, use a uniform legal distribution. Use this rule during data generation; the deployment policy comes from the learned average strategy.

### External-sampling traversal

For a designated traverser `i`:

1. At terminal states, return `i`’s net utility in big blinds.
2. At chance, sample according to the true conditional chance distribution.
3. At another player’s node, compute that player’s regret-matching strategy and sample one action.
4. At traverser nodes, recurse on every legal candidate action, yielding values `v[a]`.
5. Compute `v = sum_a strategy[a] * v[a]`.
6. Store the signed target `v[a] - v` for each legal action, along with the information-set features, mask, iteration, role, and estimator metadata.
7. Return `v`.

Do not replace these targets with realized winner labels or ordinary action-value targets. Do not clamp stored negative targets to zero. Under the selected on-policy external-sampling estimator, reach factors are represented through sampling; avoid multiplying them in again without a derivation.

Freeze network snapshots while a collection round runs. Update all traverser roles using a documented synchronous schedule, then fit the next networks. Worker outputs must record the snapshot version.

### Advantage fitting

Use a bounded uniform reservoir of historical advantage samples per role. Reservoir replacement must operate over the complete sample stream, not merely over the most recent batches.

Use iteration-weighted masked squared error for the chosen linear-weighted variant. Specify whether weights enter through sampling or loss multiplication; do not apply both unintentionally. Keep advantage target scaling stable across iterations. Unrecorded per-batch normalization can change regret matching.

Begin by reinitializing advantage networks before each fit, following the original approach. Benchmark warm starts separately rather than changing this implicitly. Train with held-out diagnostics and sufficient optimization; a fixed tiny number of batches is not a meaningful completion criterion.

### Average strategy: explicit multiplayer correctness gate

The intended linearly weighted behavioral average for role `i` is:

`average_i(a | I) = sum_t [t * reach_i(t, I) * strategy_i(t, a | I)] / sum_t [t * reach_i(t, I)]`

Here `reach_i` is the acting player’s own contribution to reaching that information set. Uniformly averaging checkpoints or naively averaging all visited policies is not equivalent.

The two-player shortcut for collecting average-strategy samples must not be copied into multiplayer without checking its sampling distribution. Collection across multiple traversers can otherwise introduce unwanted opponent-reach factors.

Before full training:

- Specify a multiplayer-valid full-averaging collection scheme or derive an unbiased importance-weighted estimator for the target above.
- Document visit/inclusion probabilities, contributions from multiple traversals, duplicate handling, and zero-probability cases.
- Validate estimated averages against exact tabular averages in tractable three-player games as well as heads-up games.
- Verify reservoir sampling and minibatch weighting preserve the intended target measure.
- If the chosen library cannot provide correct multiplayer averaging, implement and verify that component before proceeding.

Fit the average-strategy network to weighted action-probability targets using masked cross-entropy or another explicitly selected distribution loss. No importance-weight clipping without documenting its bias and evaluating the effect.

## 9. Traversal cost and algorithm extensions

External sampling still branches at every traverser decision. Multiple streets and many raise options can make each traversal expensive. Neural approximation does not remove that branching cost.

Measure nodes per traversal and tail latency for every player count. Do not introduce arbitrary depth cutoffs, terminal-value guesses, regret pruning, or sampling of traverser actions to meet a runtime target without identifying the algorithm change.

If exhaustive traverser branching is unaffordable, evaluate a published action-sampling estimator with the required probability corrections, or reduce the initial action menu. Revalidate on small games before incorporating it. Learned leaf values and decision-time search are optional future work, not hidden dependencies of this plan.

## 10. Data and distributed training

Core training data comes from the current self-play strategy profile, with every player role updated. Historical checkpoints and scripted opponents belong in evaluation initially, not mixed into regret collection as if they were current self-play.

Use CPU simulator workers and batched neural inference where measurements justify it. Keep worker snapshots fixed during collection, record seeds, and reject mixed-version rounds unless a separately defined asynchronous algorithm permits them.

Partition reservoirs by table size and role. Track street and action coverage without oversampling rare states in a way that silently changes the estimator. Any stratification needs probability corrections or a clearly defined changed objective.

Store only legal observations as neural inputs. Maintain separate random streams for dealing, action sampling, reservoir replacement, initialization, and evaluation.

## 11. Pilot, hardware sizing, and run configuration

Before a long run, measure:

- Terminal hands and traversal nodes per second.
- Traversals per second, mean and high-percentile length, by count and role.
- Network inference throughput and batching latency.
- Bytes per stored sample, reservoir memory, accelerator memory, and checkpoint size.
- Time per collection round, advantage fit, and policy fit.
- Coverage of all streets and bet candidates.

Estimate runtime from measured collection plus fitting cost. Size each reservoir as `capacity * measured bytes per sample`, including metadata and storage overhead. Set explicit CPU, accelerator, RAM, disk, wall-time, and cost limits before launch.

Version every run configuration: rules, action menu, encoder, architecture, iteration schedule, traversals per role, reservoir capacities, optimizer, learning rate, batch size, fit steps, seeds, evaluation cadence, and resource limits.

Use equal scheduling priority across table sizes initially, then allocate compute according to measured needs. Equal numbers of traversals do not mean equal difficulty or equal training time. No table size may disappear from the final training and evaluation scope.

## 12. Correctness ladder

1. Exact tabular CFR on two-player Kuhn poker: compare against known values and exact best responses.
2. Tabular external-sampling MCCFR: verify sampled update expectations against exact updates over many seeds.
3. Deep CFR on Kuhn and Leduc: confirm improving exact exploitability with enough capacity and data; compare to the tabular reference.
4. Small three-player game: verify utilities, per-player regret estimators, and average-strategy estimators against exact enumeration. Do not demand Nash convergence as a test invariant.
5. Reduced Hold’em: verify full street handling and realistic observations.
6. Full Hold’em: begin pilot runs for every count from two to nine.

These stages validate machinery; they are not substitutes for the full baseline. Gate expensive runs on documented results from each preceding stage.

## 13. Evaluation and checkpoint selection

Maintain separate development and locked final-test suites. Separate random seeds and opponent populations; tuning on development results must not leak into the final report.

For every table size, test:

- Scripted opponents spanning tight, loose, passive, aggressive, calling-heavy, and folding-heavy behavior.
- Frozen earlier checkpoints and independently trained seeds.
- Mixed tables containing different opponent styles.
- Off-menu bet sizes and boundary situations.
- Independent strong agents where compatible and available; document their rules and strength rather than calling them strong without evidence.

Rotate the evaluated agent through every position. Balance seats and use matched deals where appropriate to reduce variance. Resample complete matched groups or sessions for confidence intervals, preserving dependencies. Pair checkpoint comparisons on the same evaluation schedule.

Report net big blinds per 100 hands, confidence intervals, number of hands/sessions, position breakdown, and performance by opponent composition. Self-play win rate alone cannot establish improvement: symmetric self-play returns sum to zero.

Also report action frequencies, sizing frequencies, illegal-action count, inference latency, numerical failures, and performance in all-in/side-pot situations. Track regret-network losses and policy-fit losses as diagnostics, not substitutes for game results.

Exact exploitability is appropriate only where computable in small games. Approximate best-response attacks in full Hold’em are useful tests, not certified exploitability measurements.

Choose checkpoints using predeclared development criteria across every table size. Do not hide a weak nine-player policy behind an average dominated by heads-up performance.

## 14. Define “strong” before the final run

Create an acceptance manifest containing:

- Named benchmark opponents and table compositions for each count.
- Required performance improvements over a simple baseline, with confidence criteria.
- Maximum tolerable regression against earlier accepted checkpoints.
- Minimum evaluation precision and a fixed sample budget or valid sequential testing procedure.
- Latency and memory targets on named deployment hardware.
- Zero illegal actions and zero unresolved simulator correctness failures.

Set numerical strength thresholds after the pilot establishes benchmark difficulty and variance, before the locked test. If no credible strong reference is available, describe the result as a functioning evaluated baseline with limited strength evidence.

## 15. Checkpointing and reproducibility

A resumable training checkpoint includes all advantage networks, policy network, reservoirs, reservoir stream counters, optimizer state when applicable, iteration counters, random-generator states, configuration, dependency versions, and source revision.

Save atomically and verify restore with a deterministic continuation test. Keep periodic recovery points and separately label development-selected release candidates.

Log per-count and per-role sample counts, sample age distributions, target magnitudes, losses, legal-action entropy, gradient norms, nonfinite values, memory, throughput, and evaluation results. Pause a run for nonfinite outputs, corrupted buffers, invalid actions, or inconsistent snapshots; diagnose before resuming.

## 16. Deployment artifact

Export one policy package containing all eight table-size policies, observation schema, action generator, rules version, model metadata, and inference entry point.

At each decision:

1. Validate the observation and select the player-count policy.
2. Build exact legal candidates.
3. Produce masked probabilities and verify finiteness and normalization.
4. Sample an action using a supplied random seed or generator.
5. Return the action type and exact chip amount to the engine.

Keep stochastic play; do not substitute argmax for the trained mixed strategy. Define a legal fallback for numerical failure, log every occurrence, and require zero such failures in release validation. The engine remains authoritative on legality.

Verify exported-model parity, candidate parity, latency, reproducible sampling, and hidden-information isolation. Include a model card describing training coverage, compute, evaluation, and known limitations.

## 17. Work packages and exit criteria

| Work package | Deliverable | Exit criterion |
|---|---|---|
| Rules and engine | Versioned simulator and evaluator | Mandatory rule and invariant checks pass |
| Observation/action contract | Encoder and candidate generator | No leakage; exact amount and mask checks pass |
| Algorithm reference | Tabular CFR and MCCFR | Small-game values and estimators verified |
| Multiplayer averaging | Derived collection/weighting implementation | Agreement with exact three-player averages |
| Neural learner | Advantage and policy training | Small-game strategic results and fit diagnostics accepted |
| Pilot infrastructure | Workers, reservoirs, checkpoints, measurements | All eight counts complete reproducible pilot rounds |
| Full training | Per-count trained checkpoints | Compute budget respected; learning and coverage reviewed |
| Strength validation | Locked evaluation report | Acceptance manifest passes for every count |
| Release | Inference package and model card | Export, latency, legality, and restore checks pass |

Do not declare completion merely because a model file exists or a training loss decreases. If a player count fails its acceptance criteria, retain that failure explicitly and continue work on that count.

## 18. Immediate execution sequence

1. Freeze the rules convention and action semantics.
2. Select or implement the simulator after checking multiplayer, side-pot, clone/undo, and exact-bet support.
3. Implement the small-game reference and multiplayer averaging verification.
4. Build the information encoder, candidate-conditioned networks, and reservoirs.
5. Complete the correctness ladder.
6. Run all-count performance pilots and set hardware budgets and acceptance thresholds.
7. Launch full training jobs with periodic development evaluation and recoverable checkpoints.
8. Run locked final evaluation, package policies, and publish the measured limitations with the artifact.

## 19. Technical references

These sources inform the algorithm family. The specific multiplayer architecture, engineering gates, and release plan above are project design proposals, not claims established by the papers.

- [Deep Counterfactual Regret Minimization — Brown et al., 2019](https://proceedings.mlr.press/v97/brown19b.html): original neural regret and average-strategy framework; consult its algorithm and assumptions directly during implementation.
- [Monte Carlo Sampling for Regret Minimization in Extensive Games — Lanctot et al., 2009](https://proceedings.neurips.cc/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html): sampled regret estimators and their guarantees.
- [Regret Minimization in Games with Incomplete Information — Zinkevich et al., 2007](https://proceedings.neurips.cc/paper/2007/hash/08d98638c6fcd194a4b1e6992063e944-Abstract.html): foundational counterfactual regret framework.
- [Superhuman AI for multiplayer poker — Brown and Sandholm, 2019](https://doi.org/10.1126/science.aay2400): multiplayer precedent and a reminder to distinguish a trained blueprint from a complete search-based poker system.
