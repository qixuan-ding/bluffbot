# Multiplayer behavioral averaging estimator

This implementation uses an explicit separate trajectory pass rather than a
two-player shortcut in external-sampling regret traversals.

For fixed iteration t, let sigma be the frozen strategy profile. At every decision
sample from `q(a|I) = (1-epsilon) sigma(a|I) + epsilon / |A(I)|` with epsilon > 0.
Chance is sampled from its real distribution. All players use the proposal in this
pass. Track the product Q(h) of proposal action probabilities along the prefix,
and the product R_i(h) of player i's strategy action probabilities along it.

At each visited information set I for player i, store sigma_i(I) with weight
`t R_i(h) / Q(h)`. Store before sampling the action at I. Zero own reach yields
zero weight. Logarithmic prefix tracking avoids premature product underflow;
nonfinite weights cause failure rather than clipping.

For any concrete prefix h in I, its visit probability is pi_chance(h) Q(h).
The expected weighted contribution is therefore

`pi_chance(h) Q(h) * t R_i(h)/Q(h) * sigma_i(I)`

`= pi_chance(h) * t R_i(I) * sigma_i(I)`.

Perfect recall makes own reach R_i identical across histories in I. Summing over
histories leaves a positive chance factor depending on I, but independent of t.
It cancels when normalizing contributions across iterations. The result targets
`sum_t t R_i(t,I) sigma_i(t,I) / sum_t t R_i(t,I)`.

This assumes a fixed game/action menu, positive proposal support for every legal
action, fixed counts of averaging trajectories per iteration, and true chance
sampling. Do not change these without revisiting the derivation. Cards are
pre-shuffled independently of policy; their probabilities are part of chance.

Uniform reservoir replacement preserves the stream measure in expectation.
Training draws reservoir rows uniformly and multiplies by row weight divided by
the whole reservoir's mean weight. It does not normalize weights separately in
each minibatch. Neural parameter sharing and finite optimization can still cause
approximation error across information sets.

Tests enumerate every proposal trajectory in a three-player perfect-recall game
with two decisions by the same player and changing strategy profiles. They check
the expected unnormalized contributions against exact own-reach weighting.
This is an estimator correctness test, not proof of good multiplayer strategies.

The main practical concern is variance: reciprocal prefix-proposal probabilities
can grow large. Log maximum weights and effective sample size before scaling.
If variance is unacceptable, replace this with a verified lower-variance full
averaging scheme; do not simply remove the correction or clip weights silently.

## Default since schema 3: own-policy averaging without importance weights

The importance-weighted estimator above was measured on an Apple M5 (November 28,
2026): effective sample size about 3 of 1,768 visits at 9 players, maximum weight
about 1e12, and poor from 4 players up. It is kept as `averaging: "importance"`.

The default `averaging: "own"` runs `average_hands` trajectories per role. In a
trajectory for target player i, player i plays its current strategy sigma_i and
every other player follows a fixed, iteration-independent proposal: check/call
with probability 0.5, otherwise uniform over legal actions. Chance uses the real
deal. Only player i's decisions are stored, each as sigma_i(I) with weight t.

For a history h in I, the visit probability is
`pi_chance(h) * R_i(h) * Q_others(h)`. Q_others depends on h but not on t. Perfect
recall makes R_i(h) = R_i(I), so the expected stored mass at I in iteration t is
`t R_i(t,I) sigma_i(t,I) * C(I)`, with `C(I) = sum_{h in I} pi_chance(h) Q_others(h)`
constant across iterations. It cancels on normalization, giving exactly
`sum_t t R_i(t,I) sigma_i(t,I) / sum_t t R_i(t,I)`, with every weight equal to t.

Assumptions: the others' proposal must stay fixed for the whole run and give every
legal action positive probability, so every reachable information set has C(I) > 0.
`test_own_policy_averaging_matches_exact_normalized_average` checks the normalized
result exactly by enumerating every trajectory of a three-player game.

Trade-off: C(I) changes how often each information set appears in training, so the
policy network's capacity is spent according to the proposal's visit frequencies,
not real-play frequencies. This affects approximation quality, not the per-set target.
