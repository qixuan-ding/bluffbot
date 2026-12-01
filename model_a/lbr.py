"""Local best response (LBR): a cheap lower bound on how exploitable a policy is.

Follows Lisý & Bowling (2017), "Equilibrium Approximation Quality of Current
No-Limit Poker Bots". One seat is played by LBR; every other seat plays the
evaluated average policy. LBR tracks each opponent's hole-card range with
Bayes' rule using the policy's own action probabilities, then at each decision
picks the action with the highest one-step expected value, assuming the hand
is checked down after a call.

Multiplayer extension (no standard exists): fold equity is the probability that
every remaining opponent folds in turn, and a called raise assumes one caller.
Treat multiplayer numbers as a relative training signal, not an exact bound.

LBR's win rate against the policy, in bb/100, estimates exploitability. It
should fall as training progresses; if it does not, stop and debug.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import numpy as np
import torch
from pokerkit import Deck, StandardHighHand
from .game import PokerGame, options
from .history import CARD_INDEX
from .network import batch
from .strategies import KINDS, as_strategy, from_spec, load as load_strategy

CARDS = list(Deck.STANDARD)
COMBOS = list(combinations(range(52), 2))
COMBO_ARRAY = np.array(COMBOS)


def known_cards(game, player):
    cards = {CARD_INDEX[c] for c in game.state.hole_cards[player]}
    for group in game.state.board_cards:
        cards.update(CARD_INDEX[c] for c in group)
    return cards


def board_cards(game):
    return [c for group in game.state.board_cards for c in group]


class LBR:
    def __init__(self, policy, seat, rng, samples=100, preflop_call=True):
        # policy: a strategies.AveragePolicy / CurrentStrategy, or a bare policy Network.
        self.policy, self.seat, self.rng = as_strategy(policy), seat, rng
        self.samples, self.preflop_call = samples, preflop_call
        self.ranges = None

    def start(self, game):
        own = known_cards(game, self.seat)
        legal = np.array([a not in own and b not in own for a, b in COMBOS], dtype=np.float64)
        self.ranges = {p: legal.copy() for p in range(game.count) if p != self.seat}

    def _combo_probabilities(self, game):
        """Policy probabilities at the current node for every hole-card combo of the actor."""
        obs = game.observation()
        observations = []
        for a, b in COMBOS:
            static = obs.static.copy()
            static[:52] = 0
            static[a] = static[b] = 1
            observations.append(type(obs)(static, obs.history, obs.candidates, obs.mask))
        return self.policy.batch_probabilities(batch(observations), obs.mask, game.actor)

    def observe(self, game, action):
        """Call before an opponent's action is applied: Bayesian range update."""
        actor = game.actor
        probabilities = self._combo_probabilities(game)[:, action]
        board = {CARD_INDEX[c] for c in board_cards(game)}
        blocked = np.array([a in board or b in board for a, b in COMBOS])
        weights = self.ranges[actor] * probabilities
        weights[blocked] = 0
        if weights.sum() <= 0:
            weights = self.ranges[actor] * ~blocked  # policy gave zero probability: keep prior
        self.ranges[actor] = weights

    def _win_probability(self, game, ranges):
        """Monte Carlo equity against the given opponent ranges, board run out at random."""
        own = list(game.state.hole_cards[self.seat])
        board = board_cards(game)
        dead = known_cards(game, self.seat)
        opponents = list(ranges)
        if not opponents:
            return 1.0
        total = 0.0
        for _ in range(self.samples):
            used = set(dead)
            hands = []
            for p in opponents:
                weights = ranges[p].copy()
                clash = np.isin(COMBO_ARRAY, list(used)).any(1)
                weights[clash] = 0
                if weights.sum() <= 0:
                    break
                index = self.rng.choice(len(COMBOS), p=weights / weights.sum())
                a, b = COMBOS[index]
                used.update((a, b))
                hands.append([CARDS[a], CARDS[b]])
            else:
                remaining = [i for i in range(52) if i not in used]
                runout = [CARDS[i] for i in self.rng.choice(remaining, 5 - len(board), replace=False)]
                full = board + runout
                mine = StandardHighHand.from_game(own, full)
                theirs = [StandardHighHand.from_game(h, full) for h in hands]
                best = max(theirs)
                if mine > best:
                    total += 1
                elif mine == best:
                    total += 1 / (1 + sum(t == mine for t in theirs))
                continue
            total += 0.5  # ranges exhausted by card removal: count as a tie
        return total / self.samples

    def act(self, game):
        state = game.state
        mask, amounts = options(state)
        call = state.checking_or_calling_amount or 0
        if self.preflop_call and not any(state.board_cards):
            return 1
        live = {p: r for p, r in self.ranges.items() if state.statuses[p]}
        pot = state.total_pot_amount
        wp = self._win_probability(game, live)
        values = {1: wp * (pot + call) - call}
        if mask[0] and call > 0:
            values[0] = 0.0
        for action in np.flatnonzero(mask[2:]) + 2:
            added = amounts[action] - state.bets[self.seat]
            fold_all, caller_range, child = 1.0, None, game.clone()
            child.step(int(action))
            responders = {}
            while not child.terminal and child.actor != self.seat:
                actor = child.actor
                probabilities = self._combo_probabilities(child)
                weights = live.get(actor, self.ranges.get(actor))
                fold = probabilities[:, 0] if child.observation().mask[0] else np.zeros(len(COMBOS))
                fold_probability = float(weights @ fold / weights.sum()) if weights.sum() > 0 else 0.0
                responders[actor] = weights * (1 - fold)
                fold_all *= fold_probability
                if not child.observation().mask[0]:
                    break
                child.step(0)
            if responders:
                first = next(iter(responders))
                caller_range = dict(live)
                if responders[first].sum() > 0:
                    caller_range[first] = responders[first]
                wp_called = self._win_probability(game, caller_range)
            else:
                wp_called = wp
            values[int(action)] = fold_all * pot + (1 - fold_all) * (
                wp_called * (pot + 2 * added - call) - added)
        return max(values, key=values.get)


def _hand_seeds(seed, seat, index):
    """Each hand has its own deal and action streams, so results do not depend on worker count."""
    deal = int(np.random.default_rng(np.random.SeedSequence([seed, 8, seat, index])).integers(2**63))
    return deal, np.random.SeedSequence([seed, 7, seat, index])


def lbr_hand(strategy, count, seat, index, seed=0, samples=100, preflop_call=True, stacks_bb=100):
    """One hand with LBR in `seat`; returns LBR's result in big blinds."""
    deal, action_seed = _hand_seeds(seed, seat, index)
    rng = np.random.default_rng(action_seed)
    game = PokerGame(count, deal, (stacks_bb * 2,) * count)
    lbr = LBR(strategy, seat, rng, samples, preflop_call)
    lbr.start(game)
    while not game.terminal:
        if game.actor == seat:
            action = lbr.act(game)
        else:
            action = int(rng.choice(9, p=lbr.policy.probabilities(game.observation(), game.actor)))
            lbr.observe(game, action)
        game.step(action)
    return game.utility(seat)


_WORKER = {}


def _worker_init(spec):
    torch.set_num_threads(1)
    _WORKER['strategy'] = from_spec(spec)


def _worker_hands(jobs, count, seed, samples, preflop_call, stacks_bb):
    return [lbr_hand(_WORKER['strategy'], count, seat, index, seed, samples, preflop_call, stacks_bb)
            for seat, index in jobs]


def lbr_match(policy, count, hands_per_seat=50, seed=0, samples=100, preflop_call=True, stacks_bb=100, workers=1):
    """LBR in every seat in turn; returns LBR's win rate (bb/100) against the strategy.

    policy: AveragePolicy, CurrentStrategy, Trainer or bare policy Network. The same
    seed plays the same deals against every checkpoint.
    """
    strategy = as_strategy(policy, count)
    jobs = [(seat, index) for seat in range(count) for index in range(hands_per_seat)]
    if workers > 1 and len(jobs) > 1:
        chunks = [jobs[i::workers * 4] for i in range(min(len(jobs), workers * 4))]
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(workers, mp_context=context, initializer=_worker_init,
                                 initargs=(strategy.spec(),)) as executor:
            futures = [executor.submit(_worker_hands, chunk, count, seed, samples, preflop_call, stacks_bb)
                       for chunk in chunks]
            by_job = {}
            for chunk, future in zip(chunks, futures):
                by_job.update(zip(chunk, future.result()))
        results = [by_job[job] for job in jobs]
    else:
        results = [lbr_hand(strategy, count, seat, index, seed, samples, preflop_call, stacks_bb)
                   for seat, index in jobs]
    results = np.asarray(results, dtype=np.float64)
    half_width = 1.96 * results.std(ddof=1) / np.sqrt(len(results)) * 100 if len(results) > 1 else None
    by_seat = results.reshape(count, hands_per_seat).mean(1) * 100 if hands_per_seat else []
    return {'count': count, 'hands': len(results), 'lbr_bb_per_100': float(results.mean() * 100),
            'ci95_half_width': None if half_width is None else float(half_width),
            'seat_bb_per_100': [float(x) for x in by_seat],
            'strategy': getattr(strategy, 'kind', 'average'), 'seed': seed,
            'samples_per_equity': samples, 'preflop_call': preflop_call, 'stacks_bb': stacks_bb,
            'note': 'Lower-bound exploitability estimate; multiplayer variant is approximate.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='Training checkpoint or a small strategy file (export.py)')
    parser.add_argument('--strategy', choices=KINDS, default=None,
                        help="'average' policy (default) or 'current' regret-matched strategy")
    parser.add_argument('--hands-per-seat', type=int, default=50)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    strategy = load_strategy(args.checkpoint, args.strategy)
    report = lbr_match(strategy, strategy.count, args.hands_per_seat, seed=args.seed, samples=args.samples,
                       stacks_bb=strategy.stacks_bb, workers=args.workers)
    report['iteration'] = strategy.iteration
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
