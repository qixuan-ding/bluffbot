"""Parallel collection of one Deep CFR round with frozen networks.

Every traversal or averaging hand is a task with its own deal seed and action
seed, drawn in the main process before any work starts. Results are returned in
task order, so a round is identical for any worker count, including one
in-process worker. A NodeBudgetExceeded in any task propagates and the whole
round must be discarded, exactly as in the sequential reference.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
import os
import numpy as np
import torch
from .algorithm import Collector, neural_strategy
from .network import Network


@dataclass(frozen=True)
class Task:
    kind: str          # 'regret', 'own_average' or legacy 'average'
    actor: int         # traverser / averaging target; -1 for legacy 'average'
    deal_seed: int
    action_seed: int


@dataclass
class Result:
    task: Task
    samples: list
    nodes: int


def network_payload(networks):
    """Weights as CPU tensors; None keeps a role uniform."""
    return [None if net is None else (net.hidden, {k: v.detach().cpu() for k, v in net.state_dict().items()})
            for net in networks]


def build_networks(payload):
    networks = []
    for entry in payload:
        if entry is None:
            networks.append(None)
            continue
        hidden, state = entry
        net = Network(hidden)
        net.load_state_dict(state)
        net.eval()
        networks.append(net)
    return networks


def run_tasks(tasks, networks, game_factory, count, iteration, exploration, max_nodes):
    strategy = neural_strategy(networks)
    results = []
    for task in tasks:
        collector = Collector(strategy, np.random.default_rng(task.action_seed), max_nodes)
        game = game_factory(count, task.deal_seed)
        if task.kind == 'regret':
            _, samples = collector.regrets(game, task.actor, iteration)
        elif task.kind == 'average':  # legacy importance-weighted estimator
            samples = collector.averages(game, iteration, exploration)
        elif task.kind == 'own_average':
            samples = collector.own_averages(game, iteration, task.actor)
        else:
            raise ValueError(f'Unknown task kind {task.kind}')
        results.append(Result(task, samples, collector.nodes))
    return results


_CACHE = {}


def _worker_init():
    torch.set_num_threads(1)


def _run_chunk(token, payload, tasks, game_factory, count, iteration, exploration, max_nodes):
    # Rebuild networks once per round per worker, not once per chunk.
    if _CACHE.get('token') != token:
        _CACHE.clear()
        _CACHE.update(token=token, networks=build_networks(payload))
    return run_tasks(tasks, _CACHE['networks'], game_factory, count, iteration, exploration, max_nodes)


def make_executor(workers):
    """Spawned processes (macOS default) so workers never inherit trainer state."""
    if workers < 2:
        return None
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                               initializer=_worker_init)


def default_workers():
    return max(1, os.cpu_count() or 1)


def collect(tasks, networks, game_factory, count, iteration, exploration, max_nodes,
            executor=None, chunks_per_worker=4):
    """Run every task; return results in task order."""
    if executor is None:
        return run_tasks(tasks, networks, game_factory, count, iteration, exploration, max_nodes)
    workers = executor._max_workers
    # Interleave tasks across chunks so slow early-position traversals spread out.
    chunk_count = max(1, min(len(tasks), workers * chunks_per_worker))
    chunks = [list(range(i, len(tasks), chunk_count)) for i in range(chunk_count)]
    token = os.urandom(8).hex()
    payload = network_payload(networks)
    futures = [executor.submit(_run_chunk, token, payload, [tasks[i] for i in chunk], game_factory,
                               count, iteration, exploration, max_nodes) for chunk in chunks]
    ordered = [None] * len(tasks)
    for chunk, future in zip(chunks, futures):
        for index, result in zip(chunk, future.result()):
            ordered[index] = result
    return ordered
