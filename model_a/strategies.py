"""Strategies to evaluate: the average policy, or the current regret-matched strategy.

The average policy is what Deep CFR plays (one network, softmax over legal
actions). The current strategy is regret matching on each seat's advantage
network at the last iteration; it is what CFR is iterating on, and comparing
the two separates learning problems from averaging/fitting problems.

Both are saved as small weights-only files (a few MB) so evaluations need not
load a multi-GB training checkpoint:

    python -m model_a.export CKPT average.pt --current current.pt
"""
from pathlib import Path
import numpy as np
import torch
from . import SCHEMA_VERSION
from .network import Network, policy_probabilities, regret_match

KINDS = ('average', 'current')


def _uniform(mask):
    mask = np.asarray(mask, dtype=np.float64)
    return mask / mask.sum()


class AveragePolicy:
    kind = 'average'

    def __init__(self, network, count=2, iteration=None, stacks_bb=100):
        self.network, self.count, self.iteration, self.stacks_bb = network, count, iteration, stacks_bb

    def probabilities(self, observation, actor):
        return policy_probabilities(self.network, observation)

    @torch.no_grad()
    def batch_probabilities(self, inputs, mask, actor):
        """inputs from network.batch; mask is a (9,) bool array shared by the batch."""
        logits = self.network(inputs).double()
        logits = logits.masked_fill(~torch.as_tensor(mask)[None, :], -torch.inf)
        return torch.softmax(logits, -1).numpy()

    def spec(self):
        return {'schema': SCHEMA_VERSION, 'kind': 'average', 'count': self.count, 'iteration': self.iteration,
                'hidden': self.network.hidden, 'stacks_bb': self.stacks_bb,
                'state_dict': {k: v.detach().cpu() for k, v in self.network.state_dict().items()}}


class CurrentStrategy:
    """Regret matching on per-seat advantage networks; a seat without one plays uniform."""
    kind = 'current'

    def __init__(self, networks, count=None, iteration=None, stacks_bb=100):
        self.networks = list(networks)
        self.count = count or len(self.networks)
        self.iteration, self.stacks_bb = iteration, stacks_bb

    def probabilities(self, observation, actor):
        network = self.networks[actor]
        if network is None:
            return _uniform(observation.mask)
        return regret_match(network.values(observation), observation.mask)

    def uniform_fallback(self, observation, actor):
        """True when every legal advantage is <= 0, so regret matching plays uniform."""
        network = self.networks[actor]
        if network is None:
            return True
        values = network.values(observation)
        return not (np.maximum(values, 0)[np.asarray(observation.mask, dtype=bool)] > 0).any()

    @torch.no_grad()
    def batch_probabilities(self, inputs, mask, actor):
        mask = torch.as_tensor(mask)[None, :]
        network = self.networks[actor]
        if network is None:
            return (mask.double() / mask.sum()).expand(inputs[0].shape[0], -1).numpy().copy()
        positive = network(inputs).double().clamp(min=0) * mask
        totals = positive.sum(-1, keepdim=True)
        uniform = mask.double() / mask.sum()
        return torch.where(totals > 0, positive / totals.clamp(min=1e-300), uniform).numpy()

    def spec(self):
        hidden = next((n.hidden for n in self.networks if n is not None), None)
        return {'schema': SCHEMA_VERSION, 'kind': 'current', 'count': self.count, 'iteration': self.iteration,
                'hidden': hidden, 'stacks_bb': self.stacks_bb,
                'state_dicts': [None if n is None else {k: v.detach().cpu() for k, v in n.state_dict().items()}
                                for n in self.networks]}


def _network(hidden, state):
    network = Network(hidden)
    network.load_state_dict(state)
    network.eval()
    return network


def from_spec(spec):
    if spec.get('schema') != SCHEMA_VERSION:
        raise ValueError('Unsupported strategy schema')
    kind = spec.get('kind', 'average')  # export.py files written before 'kind' existed are average policies
    common = dict(count=spec['count'], iteration=spec.get('iteration'), stacks_bb=spec.get('stacks_bb', 100))
    if kind == 'average':
        return AveragePolicy(_network(spec['hidden'], spec['state_dict']), **common)
    if kind == 'current':
        return CurrentStrategy([None if s is None else _network(spec['hidden'], s) for s in spec['state_dicts']],
                               **common)
    raise ValueError(f'Unknown strategy kind {kind}')


def from_trainer(trainer, kind='average'):
    common = dict(count=trainer.config.count, iteration=trainer.iteration,
                  stacks_bb=getattr(trainer.config, 'stacks_bb', 100))
    if kind == 'average':
        if trainer.policy is None:
            raise ValueError('No fitted policy')
        return AveragePolicy(trainer.policy, **common)
    if kind == 'current':
        return CurrentStrategy(trainer.networks, **common)
    raise ValueError(f'Unknown strategy kind {kind}')


def as_strategy(obj, count=2):
    """Accept a strategy, a Trainer (its average policy) or a bare policy Network."""
    if hasattr(obj, 'batch_probabilities'):
        return obj
    if hasattr(obj, 'config') and hasattr(obj, 'policy'):
        return from_trainer(obj, 'average')
    if isinstance(obj, Network):
        return AveragePolicy(obj, count)
    raise TypeError(f'Not a strategy: {type(obj).__name__}')


def save(strategy, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(strategy.spec(), temporary)
    temporary.replace(path)


def load(path, kind=None):
    """Load a small strategy file, or fall back to a full training checkpoint.

    kind: required for a checkpoint ('average' or 'current'); for a strategy
    file it is checked against the file's own kind when given.
    """
    try:
        spec = torch.load(path, weights_only=True, map_location='cpu')
    except Exception:
        spec = None  # a full checkpoint holds Python objects; weights_only refuses it
    if isinstance(spec, dict) and 'trainer' not in spec:
        strategy = from_spec(spec)
        if kind is not None and strategy.kind != kind:
            raise ValueError(f'{path} holds the {strategy.kind} strategy, not {kind}')
        return strategy
    from .train import Trainer
    return from_trainer(Trainer.load(path), kind or 'average')
