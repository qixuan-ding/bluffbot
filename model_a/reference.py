"""Exact two-player Kuhn CFR reference, independent of neural training."""
from itertools import permutations, product
import numpy as np

DEALS = tuple(permutations(range(3), 2))
TERMINALS = {'cc', 'bf', 'bc', 'cbf', 'cbc'}


def payoff(cards, history):
    if history == 'bf':
        return 1.0
    if history == 'cbf':
        return -1.0
    return (1 if cards[0] > cards[1] else -1) * (2 if 'b' in history else 1)


def actions(history):
    return ('f', 'c') if history.endswith('b') else ('c', 'b')


class KuhnReference:
    def __init__(self):
        self.regrets, self.sums = {}, {}

    def strategy(self, key):
        regrets = self.regrets.setdefault(key, np.zeros(2))
        positive = np.maximum(regrets, 0)
        return positive / positive.sum() if positive.sum() else np.ones(2) / 2

    def train(self, iterations=1000):
        for _ in range(iterations):
            # Freeze the strategy throughout this exact simultaneous iteration.
            profiles = {key: self.strategy(key).copy() for key in
                        [(card, h) for card in range(3) for h in ('', 'c', 'b', 'cb')]}
            updates = {key: np.zeros(2) for key in profiles}
            def walk(cards, history, reach):
                if history in TERMINALS:
                    return payoff(cards, history)
                actor = len(history) % 2
                key = (cards[actor], history)
                sigma = profiles[key]
                values = []
                for a, label in enumerate(actions(history)):
                    child_reach = reach.copy()
                    child_reach[actor] *= sigma[a]
                    values.append(walk(cards, history + label, child_reach))
                value = float(sigma @ values)
                updates[key] += reach[1 - actor] * (np.asarray(values) - value) * (1 if actor == 0 else -1) / 6
                self.sums.setdefault(key, np.zeros(2))[:] += reach[actor] * sigma / 6
                return value
            for cards in DEALS:
                walk(cards, '', np.ones(2))
            for key, update in updates.items():
                self.regrets[key] += update
        return self

    def average(self):
        return {key: values / values.sum() if values.sum() else np.ones(2) / 2
                for key, values in self.sums.items()}

    def value(self, profile):
        def walk(cards, history):
            if history in TERMINALS:
                return payoff(cards, history)
            actor = len(history) % 2
            return sum(p * walk(cards, history + label) for p, label in
                       zip(profile[(cards[actor], history)], actions(history)))
        return sum(walk(cards, '') for cards in DEALS) / 6

    def nash_conv(self):
        profile = self.average()
        improvements = []
        base = self.value(profile)
        for actor in (0, 1):
            keys = [(c, h) for c in range(3) for h in (('', 'cb') if actor == 0 else ('c', 'b'))]
            best = -np.inf
            for choices in product(range(2), repeat=len(keys)):
                candidate = dict(profile)
                candidate.update({key: np.eye(2)[a] for key, a in zip(keys, choices)})
                best = max(best, self.value(candidate) * (1 if actor == 0 else -1))
            improvements.append(best - base * (1 if actor == 0 else -1))
        return sum(improvements)
