"""Step 2 throughput pilot: measure collection cost per table size on this machine.

For each count it runs a few real training rounds (iteration 1 uses uniform
strategies; later iterations use fitted networks, which cost more per node), and
reports the traversal size distribution, nodes per second, samples per
traversal, bytes per stored sample, peak RAM, averaging effective sample size
and maximum weight, and fitting time. It then projects a budget table.

Example (Mac, all cores):
    python -m model_a.throughput --counts 2 3 4 5 6 7 8 9 --output runs/model_a/throughput.json
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import resource
import sys
import time
import numpy as np
from .algorithm import recommended_capacity, sample_bytes
from .parallel import Task, collect, default_workers, make_executor
from .train import Config, Trainer, runtime_manifest


def peak_rss_gb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**30 if sys.platform == 'darwin' else peak / 2**20  # bytes on macOS, KiB on Linux


def traversal_sizes(trainer, executor, traversals):
    """Per-traversal node counts with the trainer's current networks (measurement only)."""
    c = trainer.config
    rng = np.random.default_rng(12345 + trainer.iteration)
    tasks = [Task('regret', actor, int(rng.integers(2**63)), int(rng.integers(2**63)))
             for actor in range(c.count) for _ in range(traversals)]
    from .game import PokerGame
    started = time.monotonic()
    results = collect(tasks, trainer.networks, PokerGame, c.count, trainer.iteration + 1,
                      c.exploration, c.max_nodes, executor)
    seconds = time.monotonic() - started
    nodes = np.array([r.nodes for r in results])
    samples = np.array([len(r.samples) for r in results])
    by_role = [float(nodes[[i for i, r in enumerate(results) if r.task.actor == a]].mean()) for a in range(c.count)]
    return {'traversals': len(results), 'seconds': seconds,
            'nodes_per_second': float(nodes.sum() / seconds),
            'traversals_per_second': float(len(results) / seconds),
            'nodes_p50': float(np.median(nodes)), 'nodes_p90': float(np.quantile(nodes, .9)),
            'nodes_p99': float(np.quantile(nodes, .99)), 'nodes_max': int(nodes.max()),
            'mean_nodes_by_role': by_role, 'samples_per_traversal': float(samples.mean())}


def pilot(count, executor, rounds=3, traversals=8, average_hands=50, measure=16, fit_steps=200, seed=0):
    config = Config(count=count, iterations=rounds, traversals=traversals, average_hands=average_hands,
                    capacity=200000, hidden=64, fit_steps=fit_steps, batch_size=256, max_nodes=5_000_000, seed=seed)
    trainer = Trainer(config)
    report = {'count': count, 'config': asdict(config), 'rounds': []}
    for _ in range(rounds):
        sizes = traversal_sizes(trainer, executor, measure)
        metrics = trainer.round(executor)
        metrics['measured'] = sizes
        metrics['fit_seconds'] = metrics['seconds'] - metrics['collection_seconds']
        report['rounds'].append(metrics)
        print(json.dumps({'count': count, 'iteration': metrics['iteration'],
                          'nodes_per_second': round(sizes['nodes_per_second']),
                          'nodes_p50': sizes['nodes_p50'], 'nodes_p99': sizes['nodes_p99'],
                          'ess': round(metrics['average_effective_sample_size'], 1),
                          'average_seen': metrics['average_seen']}), flush=True)
    stored = [s for r in trainer.advantages for s in r.items] + trainer.average.items
    per_sample = float(np.mean([sample_bytes(s) for s in stored[:5000]]))
    report['bytes_per_sample'] = per_sample
    report['capacity_per_reservoir_16gb'] = recommended_capacity(count, per_sample)
    report['peak_rss_gb'] = peak_rss_gb()
    return report


def project(report, workers, target_samples_per_role=2_000_000, iterations=200):
    """Hours to collect each role's sample target over the given iterations.

    Uses the slowest measured sample rate across rounds: early fitted networks can
    make hands very short (cheap but few samples) while uniform play is long.
    """
    rates = []
    for round_ in report['rounds']:
        m = round_['measured']
        rates.append(m['samples_per_traversal'] * m['traversals_per_second'] / report['count'])
    samples_per_second_per_role = max(min(rates), 1e-9)
    # Roles share wall-clock time, so per-role rate already accounts for all roles.
    hours = target_samples_per_role / samples_per_second_per_role / 3600
    return {'count': report['count'], 'workers': workers, 'iterations': iterations,
            'target_samples_per_role': target_samples_per_role,
            'slowest_samples_per_second_per_role': round(samples_per_second_per_role, 1),
            'collection_hours': round(hours, 1),
            'core_hours': round(hours * workers, 1),
            'capacity_per_reservoir_16gb': report['capacity_per_reservoir_16gb'],
            'final_average_effective_sample_size': report['rounds'][-1]['average_effective_sample_size'],
            'average_seen': report['rounds'][-1]['average_seen']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=int, nargs='+', default=list(range(2, 10)))
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--workers', type=int, default=default_workers())
    parser.add_argument('--target-samples', type=int, default=2_000_000)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    executor = make_executor(args.workers)
    try:
        reports = [pilot(n, executor, args.rounds) for n in args.counts]
    finally:
        if executor is not None:
            executor.shutdown(cancel_futures=True)
    budget = [project(r, args.workers, args.target_samples, args.iterations) for r in reports]
    result = {'machine': {'platform': platform.platform(), 'processor': platform.processor(),
                          'workers': args.workers}, 'manifest': runtime_manifest(),
              'reports': reports, 'budget': budget}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(budget, indent=2))


if __name__ == '__main__':
    main()
