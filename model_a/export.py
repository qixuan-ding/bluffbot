"""Inference-only artifact export and player-count routing."""
import argparse
from pathlib import Path
import numpy as np
import torch
from . import SCHEMA_VERSION
from .game import options
from .network import Network, policy_probabilities
from .train import Trainer, runtime_manifest


def export(trainer, path):
    if trainer.policy is None:
        raise ValueError('No fitted policy to export')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save({'schema': SCHEMA_VERSION, 'count': trainer.config.count,
                'iteration': trainer.iteration, 'hidden': trainer.config.hidden,
                'stacks_bb': getattr(trainer.config, 'stacks_bb', 100),
                'kind': 'average', 'state_dict': trainer.policy.state_dict(),
                'validated_strength': False, 'manifest': runtime_manifest()}, temporary)
    temporary.replace(path)


class PolicyPackage:
    def __init__(self, paths, require_all_counts=True):
        self.networks = {}
        for path in paths:
            saved = torch.load(path, weights_only=True, map_location='cpu')
            if saved['schema'] != SCHEMA_VERSION:
                raise ValueError('Unsupported policy schema')
            if saved.get('stacks_bb', 100) != 100:
                raise ValueError('Release packages hold 100 BB policies; the 200 BB policy is for Slumbot only')
            count = saved['count']
            if count not in range(2, 10) or count in self.networks:
                raise ValueError('Invalid or duplicate table-size policy')
            network = Network(saved['hidden'])
            network.load_state_dict(saved['state_dict'])
            network.eval()
            self.networks[count] = network
        if require_all_counts and set(self.networks) != set(range(2, 10)):
            raise ValueError('A complete release requires every table size 2–9')

    def probabilities(self, game):
        return policy_probabilities(self.networks[game.count], game.observation())

    def act(self, game, rng):
        probabilities = self.probabilities(game)
        action = int(rng.choice(len(probabilities), p=probabilities))
        mask, amounts = options(game.state)
        if not mask[action]:
            raise RuntimeError('Exported policy chose illegal action')
        return {'action': action, 'raise_to': amounts[action], 'probabilities': probabilities.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path, help='Average-policy file (also the PolicyPackage format)')
    parser.add_argument('--current', type=Path,
                        help='Also write the current regret-matched strategy (per-seat advantage networks)')
    args = parser.parse_args()
    trainer = Trainer.load(args.checkpoint)
    export(trainer, args.output)
    if args.current:
        from .strategies import from_trainer, save
        save(from_trainer(trainer, 'current'), args.current)


if __name__ == '__main__':
    main()
