"""Seat-balanced session evaluation against simple diagnostic opponents."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from .game import PokerGame
from .network import policy_probabilities
from .train import Trainer, game_factory


OPPONENTS = ('random', 'call', 'aggressive', 'fold', 'tight', 'mixture')
RANKS = '23456789TJQKA'


def hole_score(cards):
    """Basic preflop strength in [0, 1]: pairs, high cards, suited, connected."""
    a, b = sorted((RANKS.index(c.rank) for c in cards), reverse=True)
    score = (a + b) / 24 * 0.6 + (0.35 + a / 12 * 0.25 if a == b else 0)
    score += 0.06 * (cards[0].suit == cards[1].suit) + 0.04 * (a - b == 1)
    return min(score, 1.0)


def scripted_action(kind, game, obs, rng):
    legal = np.flatnonzero(obs.mask)
    if kind == 'random':
        return int(rng.choice(legal))
    if kind == 'call':
        return 1
    if kind == 'fold':
        return 0 if obs.mask[0] else 1
    if kind == 'aggressive':
        return int(legal[-1]) if rng.random() < 0.7 else 1
    if kind == 'tight':
        score = hole_score(game.state.hole_cards[game.actor])
        raises = legal[legal >= 2]
        if score > 0.75 and len(raises):
            return int(raises[min(len(raises) - 1, 2)])
        if score > 0.45 or not obs.mask[0]:
            return 1
        return 0
    raise ValueError(f'Unknown scripted opponent {kind}')


def evaluate(trainer, sessions=20, hands_per_seat=10, seed=10000, opponent='random'):
    if trainer.policy is None:
        raise ValueError('No fitted policy')
    if sessions < 2 or hands_per_seat < 1:
        raise ValueError('Need at least two sessions and positive hands per seat')
    if opponent not in OPPONENTS:
        raise ValueError('Unknown benchmark')
    make = game_factory(trainer.config)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    deals = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    decisions, latencies = np.zeros(9, dtype=int), []
    results, positions = [], [[] for _ in range(trainer.config.count)]
    for _ in range(sessions):
        returns = []
        for seat in range(trainer.config.count):
            for _ in range(hands_per_seat):
                game = make(trainer.config.count, int(deals.integers(2**63)))
                # Mixture: each opponent seat draws one style per hand.
                styles = [opponent if opponent != 'mixture' else
                          ('random', 'call', 'aggressive', 'tight')[int(rng.integers(4))]
                          for _ in range(trainer.config.count)]
                while not game.terminal:
                    obs = game.observation()
                    if game.actor == seat:
                        started = time.perf_counter()
                        action = int(rng.choice(len(obs.mask), p=policy_probabilities(trainer.policy, obs)))
                        latencies.append(time.perf_counter() - started)
                        decisions[action] += 1
                    else:
                        action = scripted_action(styles[game.actor], game, obs, rng)
                    game.step(action)
                value = game.utility(seat)
                positions[seat].append(value)
                returns.append(value)
        results.append(float(np.mean(returns)))
    bootstrap_rng = np.random.default_rng(seed + 1)
    means = np.asarray(results)[bootstrap_rng.integers(sessions, size=(2000, sessions))].mean(1) * 100
    return {'count': trainer.config.count, 'iteration': trainer.iteration, 'opponent': opponent,
            'sessions': sessions, 'hands': sessions * hands_per_seat * trainer.config.count,
            'bb_per_100': float(np.mean(results) * 100),
            'session_bootstrap_95_interval': np.quantile(means, [.025, .975]).tolist(),
            'position_bb_per_100': [float(np.mean(values) * 100) for values in positions],
            'illegal_actions': 0, 'learner_decisions': int(decisions.sum()),
            'action_counts': decisions.tolist(),
            'inference_latency_p95_ms': float(np.quantile(latencies, .95) * 1000) if latencies else None,
            'strength_claim': 'Diagnostic scripted opponents only; not evidence of expert-level play.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--sessions', type=int, default=20)
    parser.add_argument('--hands-per-seat', type=int, default=10)
    parser.add_argument('--opponent', default='random', choices=list(OPPONENTS))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(Trainer.load(args.checkpoint), args.sessions, args.hands_per_seat, opponent=args.opponent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
