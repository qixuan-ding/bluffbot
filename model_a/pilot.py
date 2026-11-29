"""Measure full-stack traversal feasibility; never replace aborted values by guesses."""
import argparse
import json
import time
import numpy as np
from .algorithm import Collector, NodeBudgetExceeded, neural_strategy
from .game import PokerGame


def pilot(count, max_nodes=500, traversals=1, seed=0):
    rng = np.random.default_rng(seed)
    report = {'count': count, 'max_nodes_per_traversal': max_nodes, 'traversals': []}
    for actor in range(count):
        for _ in range(traversals):
            collector = Collector(neural_strategy([None] * count), rng, max_nodes)
            start = time.monotonic()
            try:
                _, samples = collector.regrets(PokerGame(count, int(rng.integers(2**63))), actor, 1)
                status = 'complete'
                sample_count = len(samples)
            except NodeBudgetExceeded:
                status, sample_count = 'budget_exceeded_discarded', 0
            report['traversals'].append({'actor': actor, 'status': status, 'nodes': collector.nodes,
                                         'seconds': time.monotonic() - start, 'samples': sample_count})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=int, nargs='+', default=list(range(2, 10)))
    parser.add_argument('--max-nodes', type=int, default=500)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    reports = [pilot(n, args.max_nodes) for n in args.counts]
    from pathlib import Path
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
