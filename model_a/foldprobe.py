"""Fold-rate probe: how the average policy and the current strategy respond to bets.

Spots come from hands played by the average policy (what the benchmark plays),
heads-up, in self-play and against the scripted tight bot. At every spot where
the learner faces a bet it could fold to, both strategies' fold / call / raise
probabilities are recorded, by street and by hand equity against a random hand.

If the current strategy folds weak hands and the average policy does not, the
gap is in averaging or policy fitting. If neither folds, it is in learning.
`uniform_fallback` is the share of spots where every advantage is <= 0, so
regret matching plays uniform (7 of 9 actions are raises preflop).

    python -m model_a.foldprobe average.pt current.pt --hands 2000 --output fold.json
"""
import argparse
import json
from pathlib import Path
import numpy as np
from pokerkit import Deck, StandardHighHand
from .evaluate import scripted_action
from .game import PokerGame
from .strategies import load

CARDS = list(Deck.STANDARD)
STREETS = {0: 'preflop', 3: 'flop', 4: 'turn', 5: 'river'}
BUCKETS = ((0.0, 0.35), (0.35, 0.5), (0.5, 0.65), (0.65, 1.01))
BUCKET_NAMES = ('<35%', '35-50%', '50-65%', '>=65%')


def equity(hole, board, rng, samples=200):
    """Monte Carlo equity of `hole` against one uniformly random hand, board run out at random."""
    used = {str(c) for c in hole} | {str(c) for c in board}
    deck = [c for c in CARDS if str(c) not in used]
    total = 0.0
    for _ in range(samples):
        drawn = [deck[i] for i in rng.choice(len(deck), 2 + 5 - len(board), replace=False)]
        full = list(board) + drawn[2:]
        mine = StandardHighHand.from_game(list(hole), full)
        theirs = StandardHighHand.from_game(drawn[:2], full)
        total += 1.0 if mine > theirs else 0.5 if mine == theirs else 0.0
    return total / samples


def bucket(value):
    return next(i for i, (low, high) in enumerate(BUCKETS) if low <= value < high)


def _empty():
    return {'spots': 0, 'average': np.zeros(3), 'current': np.zeros(3), 'uniform_fallback': 0}


def _split(probabilities):
    return np.array([probabilities[0], probabilities[1], probabilities[2:].sum()])


def probe(average, current, hands=2000, seed=0, opponents=('self', 'tight'), samples=200):
    if average.count != 2:
        raise ValueError('The fold probe is heads-up only')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 11]))
    deals = np.random.default_rng(np.random.SeedSequence([seed, 12]))
    stacks = (average.stacks_bb * 2,) * 2
    tables = {}
    for opponent in opponents:
        cells = {}
        for hand in range(hands):
            game = PokerGame(2, int(deals.integers(2**63)), stacks)
            learner_seat = hand % 2
            while not game.terminal:
                obs, actor = game.observation(), game.actor
                learner = opponent == 'self' or actor == learner_seat
                if learner and obs.mask[0] and (game.state.checking_or_calling_amount or 0) > 0:
                    board = [c for group in game.state.board_cards for c in group]
                    street = STREETS[len(board)]
                    eq = equity(game.state.hole_cards[actor], board, rng, samples)
                    p_average = average.probabilities(obs, actor)
                    p_current = current.probabilities(obs, actor)
                    for key in ((street, BUCKET_NAMES[bucket(eq)]), (street, 'all'), ('all', 'all')):
                        cell = cells.setdefault(key, _empty())
                        cell['spots'] += 1
                        cell['average'] += _split(p_average)
                        cell['current'] += _split(p_current)
                        cell['uniform_fallback'] += bool(current.uniform_fallback(obs, actor))
                if learner:
                    action = int(rng.choice(9, p=average.probabilities(obs, actor)))
                else:
                    action = scripted_action(opponent, game, obs, rng)
                game.step(action)
        rows = []
        for (street, eq_bucket), cell in sorted(cells.items(), key=lambda kv: _order(kv[0])):
            n = cell['spots']
            rows.append({'street': street, 'equity': eq_bucket, 'spots': n,
                         **{f'average_{k}': float(v / n) for k, v in zip(('fold', 'call', 'raise'), cell['average'])},
                         **{f'current_{k}': float(v / n) for k, v in zip(('fold', 'call', 'raise'), cell['current'])},
                         'uniform_fallback': cell['uniform_fallback'] / n})
        tables[opponent] = rows
    return {'iteration': average.iteration, 'hands_per_opponent': hands, 'seed': seed,
            'equity_samples': samples, 'tables': tables}


def _order(key):
    street, eq_bucket = key
    streets = ['preflop', 'flop', 'turn', 'river', 'all']
    buckets = list(BUCKET_NAMES) + ['all']
    return streets.index(street), buckets.index(eq_bucket)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('average', type=Path, help='Average-policy file or checkpoint')
    parser.add_argument('current', type=Path, help='Current-strategy file or checkpoint')
    parser.add_argument('--hands', type=int, default=2000, help='Hands per opponent')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--samples', type=int, default=200, help='Monte Carlo samples per equity estimate')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = probe(load(args.average, 'average'), load(args.current, 'current'), args.hands, args.seed,
                   samples=args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    for opponent, rows in report['tables'].items():
        print(opponent)
        for r in rows:
            print(f"  {r['street']:>7} {r['equity']:>7} n={r['spots']:5d}  avg fold {r['average_fold']:.2f} "
                  f"call {r['average_call']:.2f}  | cur fold {r['current_fold']:.2f} call {r['current_call']:.2f}"
                  f"  uniform {r['uniform_fallback']:.2f}")


if __name__ == '__main__':
    main()
