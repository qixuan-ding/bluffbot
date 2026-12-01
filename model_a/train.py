"""Synchronous Deep CFR training with atomic, fully resumable CPU checkpoints."""
import argparse
from functools import partial
from dataclasses import asdict, dataclass
import json
import hashlib
import importlib.metadata
import platform
from pathlib import Path
import time
import numpy as np
import torch
from . import SCHEMA_VERSION
from .algorithm import Reservoir
from .game import PokerGame
from .network import Network, batch
from .parallel import Task, collect, default_workers, make_executor


def runtime_manifest():
    sources = sorted(Path(__file__).parent.glob('*.py'))
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'dependencies': {name: importlib.metadata.version(name) for name in ('numpy', 'torch', 'pokerkit')},
            'source_sha256': digest.hexdigest(), 'rules': 'NLHE_blinds_1_2_no_rake_stacks_per_config',
            'averaging': 'own_on_policy_fixed_others_v1 (default) / full_support_own_reach_importance_v1'}


@dataclass
class Config:
    count: int = 2
    iterations: int = 10
    traversals: int = 10
    average_hands: int = 100
    capacity: int = 10000
    hidden: int = 64
    fit_steps: int = 100
    batch_size: int = 64
    learning_rate: float = 0.001
    exploration: float = 0.2
    max_nodes: int = 100000
    seed: int = 0
    stacks_bb: int = 100  # 200 only for the heads-up Slumbot benchmark policy
    averaging: str = 'own'  # 'own': per-role, no importance weights; 'importance': legacy

    def validate(self):
        if type(self.count) is not int or not 2 <= self.count <= 9:
            raise ValueError('count must be 2–9')
        for key in ('iterations', 'traversals', 'average_hands', 'capacity', 'hidden', 'fit_steps', 'batch_size', 'max_nodes'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f'{key} must be a positive integer')
        if self.averaging not in ('own', 'importance'):
            raise ValueError("averaging must be 'own' or 'importance'")
        if type(self.stacks_bb) is not int or not 10 <= self.stacks_bb <= 500:
            raise ValueError('stacks_bb must be an integer from 10 to 500')
        if not 0 < self.exploration <= 1 or not 0 < self.learning_rate < 1:
            raise ValueError('Invalid exploration or learning rate')


def fit(network, reservoir, config, rng, policy=False):
    if not reservoir.items:
        raise ValueError('Cannot fit an empty reservoir')
    network.train()
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    mean_weight = np.mean([s.weight for s in reservoir.items], dtype=np.float64)
    if mean_weight <= 0 or not np.isfinite(mean_weight):
        raise FloatingPointError('Invalid reservoir mean weight')
    losses = []
    for _ in range(config.fit_steps):
        samples = [reservoir.items[int(i)] for i in rng.integers(len(reservoir.items), size=config.batch_size)]
        inputs = batch([s.observation for s in samples])
        mask = inputs[-1]
        targets = torch.tensor(np.stack([s.target for s in samples]).astype(np.float32))
        weights = torch.tensor([s.weight / mean_weight for s in samples], dtype=torch.float64)
        values = network(inputs)
        if policy:
            log_probs = torch.log_softmax(values.masked_fill(~mask, -1e9), -1)
            per_sample = -(targets * log_probs).sum(-1)
        else:
            per_sample = (((values - targets) ** 2) * mask).sum(-1) / mask.sum(-1)
        loss = (per_sample * weights).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    network.eval()
    return float(np.mean(losses))


def game_factory(config):
    """PokerGame at the configured depth (picklable for worker processes)."""
    stacks_bb = getattr(config, 'stacks_bb', 100)
    if stacks_bb == 100:
        return PokerGame  # module global, so tests and Kuhn validation can substitute it
    return partial(PokerGame, stacks=(stacks_bb * 2,) * config.count)


class Trainer:
    def __init__(self, config):
        config.validate()
        self.config = config
        torch.set_num_threads(1)
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(np.random.SeedSequence([config.seed, 0]))
        self.deal_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 1]))
        self.fit_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 2]))
        self.iteration = 0
        self.networks = [None] * config.count
        self.policy = None
        self.advantages = [Reservoir(config.capacity, config.seed + 100 + i) for i in range(config.count)]
        self.average = Reservoir(config.capacity, config.seed + 200)

    def round(self, executor=None):
        """One iteration. Pass an executor from parallel.make_executor to collect in parallel;
        the result is identical for any worker count."""
        c, iteration = self.config, self.iteration + 1
        started = time.monotonic()
        tasks = []
        for actor in range(c.count):
            for _ in range(c.traversals):
                tasks.append(Task('regret', actor, int(self.deal_rng.integers(2**63)), int(self.rng.integers(2**63))))
        if getattr(c, 'averaging', 'importance') == 'own':
            # average_hands trajectories per role, each storing only that role's decisions.
            for actor in range(c.count):
                for _ in range(c.average_hands):
                    tasks.append(Task('own_average', actor, int(self.deal_rng.integers(2**63)),
                                      int(self.rng.integers(2**63))))
        else:
            for _ in range(c.average_hands):
                tasks.append(Task('average', -1, int(self.deal_rng.integers(2**63)), int(self.rng.integers(2**63))))
        results = collect(tasks, self.networks, game_factory(c), c.count, iteration, c.exploration,
                          c.max_nodes, executor)
        staged = [[] for _ in range(c.count)]
        averages, total_nodes, max_traversal_nodes = [], 0, 0
        for result in results:
            total_nodes += result.nodes
            if result.task.kind == 'regret':
                max_traversal_nodes = max(max_traversal_nodes, result.nodes)
            if result.task.kind == 'regret':
                staged[result.task.actor].extend(result.samples)
            else:
                averages.extend(result.samples)
        collected = time.monotonic()
        # Commit only after all traversals complete. On any failure, restart the
        # process from its last checkpoint; do not keep using this mutable object.
        for reservoir, samples in zip(self.advantages, staged):
            for sample in samples:
                reservoir.add(sample)
        for sample in averages:
            self.average.add(sample)
        networks = [Network(c.hidden) if memory.items else None for memory in self.advantages]
        losses = [fit(net, memory, c, self.fit_rng) if net is not None else None
                  for net, memory in zip(networks, self.advantages)]
        policy = Network(c.hidden)
        policy_loss = fit(policy, self.average, c, self.fit_rng, policy=True)
        self.networks, self.policy, self.iteration = networks, policy, iteration
        return {'iteration': iteration, 'count': c.count, 'nodes': total_nodes,
                'max_traversal_nodes': max_traversal_nodes,
                'seconds': time.monotonic() - started, 'collection_seconds': collected - started,
                'workers': executor._max_workers if executor is not None else 1,
                'advantage_losses': losses,
                'policy_loss': policy_loss, 'advantage_seen': [r.seen for r in self.advantages],
                'average_seen': self.average.seen,
                'max_average_weight': max(s.weight for s in self.average.items),
                'average_effective_sample_size': effective_sample_size(self.average)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save({'schema': SCHEMA_VERSION, 'trainer': self, 'torch_rng': torch.get_rng_state(),
                    'manifest': runtime_manifest()}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        # Checkpoints contain Python training state. Load only local trusted files.
        saved = torch.load(path, weights_only=False, map_location='cpu')
        if saved['schema'] != SCHEMA_VERSION:
            raise ValueError('Unsupported checkpoint schema')
        torch.set_num_threads(1)
        torch.set_rng_state(saved['torch_rng'])
        return saved['trainer']


def effective_sample_size(reservoir):
    weights = np.array([sample.weight for sample in reservoir.items], dtype=np.float64)
    weights /= weights.max()
    return float(weights.sum() ** 2 / (weights @ weights))


def truncate_metrics(path, iteration):
    """Keep only metrics rows up to `iteration` (atomic rewrite). Rows past a resumed
    checkpoint belong to iterations that will be retrained."""
    path = Path(path)
    if not path.exists():
        return 0
    lines = path.read_text().splitlines()
    kept = [line for line in lines if line.strip() and json.loads(line)['iteration'] <= iteration]
    dropped = sum(1 for line in lines if line.strip()) - len(kept)
    if dropped:
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(''.join(line + '\n' for line in kept))
        temporary.replace(path)
    return dropped


def should_save(iteration, target, save_every):
    return iteration % save_every == 0 or iteration >= target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--iterations', type=int, help='Absolute iteration target; may extend a resumed run')
    parser.add_argument('--workers', type=int, default=default_workers(),
                        help='Collection processes (default: all CPU cores); does not change results')
    parser.add_argument('--save-every', type=int, default=1,
                        help='Write a checkpoint every N iterations (the final iteration is always saved); '
                             'a crash loses at most N-1 iterations')
    args = parser.parse_args()
    if args.save_every < 1:
        parser.error('--save-every must be at least 1')
    if args.resume and args.config:
        parser.error('Resume uses the saved config; omit --config')
    trainer = Trainer.load(args.resume) if args.resume else Trainer(Config(**(json.loads(args.config.read_text()) if args.config else {})))
    if args.iterations is not None:
        if args.iterations <= trainer.iteration:
            parser.error('--iterations must exceed the completed iteration')
        trainer.config.iterations = args.iterations
        trainer.config.validate()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        dropped = truncate_metrics(args.output / 'metrics.jsonl', trainer.iteration)
        if dropped:
            print(f'Dropped {dropped} metrics rows past resumed iteration {trainer.iteration}', flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(runtime_manifest(), indent=2) + '\n')
    (args.output / 'config.json').write_text(json.dumps(asdict(trainer.config), indent=2) + '\n')
    executor = make_executor(args.workers)
    try:
        while trainer.iteration < trainer.config.iterations:
            metrics = trainer.round(executor)
            if should_save(trainer.iteration, trainer.config.iterations, args.save_every):
                trainer.save(args.output / f'iteration_{trainer.iteration:05d}.pt')
            with (args.output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics) + '\n')
            print(json.dumps(metrics), flush=True)
    finally:
        if executor is not None:
            executor.shutdown(cancel_futures=True)


if __name__ == '__main__':
    # Construct classes from their importable module, never pickle __main__.
    from model_a.train import main as canonical_main
    canonical_main()
