"""Neural learning diagnostic against an exact Kuhn best response."""
import argparse
import json
from pathlib import Path
import numpy as np
from .game import Observation, STATIC_WIDTH, NUM_ACTIONS, CANDIDATE_WIDTH
from .network import policy_probabilities
from .reference import KuhnReference, DEALS, TERMINALS, actions, payoff
from .train import Config, Trainer


class KuhnGame:
    count = 2
    def __init__(self, count=2, seed=0, *, cards=None, history=''):
        if count != 2:
            raise ValueError('Reference Kuhn is two-player')
        self.cards = cards if cards is not None else DEALS[int(np.random.default_rng(seed).integers(6))]
        self.history = history
    @property
    def actor(self):
        return len(self.history) % 2
    @property
    def terminal(self):
        return self.history in TERMINALS
    def clone(self):
        return KuhnGame(cards=self.cards, history=self.history)
    def step(self, action):
        self.history += actions(self.history)[action]
    def utility(self, player):
        return payoff(self.cards, self.history) * (1 if player == 0 else -1)
    def observation(self):
        static = np.zeros(STATIC_WIDTH, dtype=np.float32)
        static[self.cards[self.actor]] = 1
        history = np.zeros((max(1, len(self.history)), 21), dtype=np.float32)
        for i, label in enumerate(self.history):
            history[i, 0] = 1
            history[i, 1 + i % 2] = 1
            history[i, {'c': 14, 'b': 15, 'f': 16}[label]] = 1
        candidates = np.zeros((NUM_ACTIONS, CANDIDATE_WIDTH), dtype=np.float32)
        for i, label in enumerate(actions(self.history)):
            candidates[i, {'f': 0, 'c': 1, 'b': 3}[label]] = 1
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        mask[:2] = True
        return Observation(static, history, candidates, mask)


def policy_diagnostics(trainer):
    reference = KuhnReference()
    profile = {}
    for card in range(3):
        for history in ('', 'c', 'b', 'cb'):
            actor = len(history) % 2
            cards = [0, 0]
            cards[actor] = card
            cards[1 - actor] = (card + 1) % 3
            obs = KuhnGame(cards=tuple(cards), history=history).observation()
            profile[(card, history)] = policy_probabilities(trainer.policy, obs)[:2]
    # Reuse independent exact enumeration for every deterministic best response.
    reference.sums = profile
    return {'value_player_zero': reference.value(profile), 'nash_conv': reference.nash_conv()}


def run(iterations=50, fit_steps=50, seed=0):
    import model_a.train as training
    original = training.PokerGame
    training.PokerGame = KuhnGame
    try:
        trainer = Trainer(Config(iterations=iterations, traversals=30, average_hands=50,
                                 capacity=10000, hidden=32, fit_steps=fit_steps,
                                 batch_size=64, seed=seed))
        history = []
        for iteration in range(iterations):
            trainer.round()
            if (iteration + 1) % 10 == 0 or iteration == iterations - 1:
                report = {'iteration': trainer.iteration, **policy_diagnostics(trainer)}
                history.append(report)
                print(json.dumps(report), flush=True)
        return {'game': 'two_player_kuhn_only', 'seed': seed,
                'iterations': iterations, 'fit_steps': fit_steps, 'learning_curve': history,
                'acceptance': {'nash_conv_threshold': 0.1, 'required_recent_evaluations': 3,
                               'passed': len(history) >= 3 and all(row['nash_conv'] < .1 for row in history[-3:])}}
    finally:
        training.PokerGame = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=50)
    parser.add_argument('--fit-steps', type=int, default=50)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.iterations, args.fit_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
