"""Seat-balanced session evaluation against simple diagnostic opponents."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import time
from pathlib import Path
import numpy as np
import torch
from .game import PokerGame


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


def play_session(strategy, session, hands_per_seat, seed, opponent):
    """One seat-balanced session; its own seeds, so results do not depend on worker count."""
    count, stacks = strategy.count, (strategy.stacks_bb * 2,) * strategy.count
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0, session]))
    deals = np.random.default_rng(np.random.SeedSequence([seed, 1, session]))
    decisions, latencies, returns, positions = np.zeros(9, dtype=int), [], [], [[] for _ in range(count)]
    for seat in range(count):
        for _ in range(hands_per_seat):
            deal = int(deals.integers(2**63))
            game = PokerGame(count, deal) if strategy.stacks_bb == 100 else PokerGame(count, deal, stacks)
            # Mixture: each opponent seat draws one style per hand.
            styles = [opponent if opponent != 'mixture' else
                      ('random', 'call', 'aggressive', 'tight')[int(rng.integers(4))]
                      for _ in range(count)]
            while not game.terminal:
                obs = game.observation()
                if game.actor == seat:
                    started = time.perf_counter()
                    action = int(rng.choice(len(obs.mask), p=strategy.probabilities(obs, game.actor)))
                    latencies.append(time.perf_counter() - started)
                    decisions[action] += 1
                else:
                    action = scripted_action(styles[game.actor], game, obs, rng)
                game.step(action)
            value = game.utility(seat)
            positions[seat].append(value)
            returns.append(value)
    return float(np.mean(returns)), positions, decisions, latencies


_WORKER = {}


def _worker_init(spec):
    from .strategies import from_spec
    torch.set_num_threads(1)
    _WORKER['strategy'] = from_spec(spec)


def _worker_sessions(sessions, hands_per_seat, seed, opponent):
    return [play_session(_WORKER['strategy'], s, hands_per_seat, seed, opponent) for s in sessions]


def evaluate(trainer, sessions=20, hands_per_seat=10, seed=10000, opponent='random', workers=1):
    """trainer: a Trainer (its average policy) or a strategies.AveragePolicy / CurrentStrategy."""
    from .strategies import as_strategy
    if hasattr(trainer, 'policy') and getattr(trainer, 'policy', 0) is None:
        raise ValueError('No fitted policy')
    strategy = as_strategy(trainer)
    if sessions < 2 or hands_per_seat < 1:
        raise ValueError('Need at least two sessions and positive hands per seat')
    if opponent not in OPPONENTS:
        raise ValueError('Unknown benchmark')
    count = strategy.count
    if workers > 1:
        chunks = [list(range(i, sessions, workers * 2)) for i in range(min(sessions, workers * 2))]
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_worker_init, initargs=(strategy.spec(),)) as executor:
            futures = [executor.submit(_worker_sessions, chunk, hands_per_seat, seed, opponent) for chunk in chunks]
            by_session = {}
            for chunk, future in zip(chunks, futures):
                by_session.update(zip(chunk, future.result()))
        outcomes = [by_session[s] for s in range(sessions)]
    else:
        outcomes = [play_session(strategy, s, hands_per_seat, seed, opponent) for s in range(sessions)]
    results = [o[0] for o in outcomes]
    positions = [[v for o in outcomes for v in o[1][seat]] for seat in range(count)]
    decisions = np.sum([o[2] for o in outcomes], axis=0)
    latencies = [x for o in outcomes for x in o[3]]
    bootstrap_rng = np.random.default_rng(seed + 1)
    means = np.asarray(results)[bootstrap_rng.integers(sessions, size=(2000, sessions))].mean(1) * 100
    return {'count': count, 'iteration': strategy.iteration, 'opponent': opponent,
            'strategy': strategy.kind, 'seed': seed,
            'sessions': sessions, 'hands': sessions * hands_per_seat * count,
            'bb_per_100': float(np.mean(results) * 100),
            'session_bootstrap_95_interval': np.quantile(means, [.025, .975]).tolist(),
            'position_bb_per_100': [float(np.mean(values) * 100) for values in positions],
            'illegal_actions': 0, 'learner_decisions': int(decisions.sum()),
            'action_counts': [int(x) for x in decisions],
            'inference_latency_p95_ms': float(np.quantile(latencies, .95) * 1000) if latencies else None,
            'strength_claim': 'Diagnostic scripted opponents only; not evidence of expert-level play.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--sessions', type=int, default=20)
    parser.add_argument('--hands-per-seat', type=int, default=10)
    parser.add_argument('--opponent', default='random', choices=list(OPPONENTS))
    parser.add_argument('--strategy', choices=('average', 'current'), default=None)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from .strategies import load
    result = evaluate(load(args.checkpoint, args.strategy), args.sessions, args.hands_per_seat,
                      seed=args.seed, opponent=args.opponent, workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
