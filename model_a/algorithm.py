"""External-sampling regret collection and separate importance-weighted averaging."""
from dataclasses import dataclass
import math
import numpy as np
from .network import regret_match


@dataclass
class Sample:
    observation: object
    target: np.ndarray
    weight: float


@dataclass(slots=True)
class CompactObservation:
    """Float16 copy of an Observation for replay memory (about half the bytes).

    Stack, pot and bet features are in big blinds with half-chip steps, which
    float16 stores exactly below 1024 BB. Importance weights stay float64 on Sample.
    """
    static: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    mask: np.ndarray


def compact(sample):
    observation = sample.observation
    if all(hasattr(observation, k) for k in ('static', 'history', 'candidates', 'mask')) \
            and not isinstance(observation, CompactObservation):
        observation = CompactObservation(observation.static.astype(np.float16),
                                         observation.history.astype(np.float16),
                                         observation.candidates.astype(np.float16),
                                         np.asarray(observation.mask, dtype=bool))
    target = np.asarray(sample.target)
    if target.dtype.kind == 'f':
        target = target.astype(np.float16)
    return Sample(observation, target, float(sample.weight))


def sample_bytes(sample):
    """Approximate resident bytes of one stored sample (arrays plus object overhead)."""
    o = sample.observation
    arrays = [sample.target] + ([o.static, o.history, o.candidates, o.mask] if hasattr(o, 'static') else [])
    return sum(a.nbytes + 112 for a in arrays) + 2 * 72


class Reservoir:
    def __init__(self, capacity, seed):
        if capacity < 1:
            raise ValueError('Reservoir capacity must be positive')
        self.capacity, self.seen = capacity, 0
        self.rng = np.random.default_rng(seed)
        self.items = []

    def add(self, sample):
        if not math.isfinite(sample.weight) or sample.weight < 0:
            raise ValueError('Invalid sample weight')
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(compact(sample))
        else:
            slot = int(self.rng.integers(self.seen))
            if slot < self.capacity:
                self.items[slot] = compact(sample)


class NodeBudgetExceeded(RuntimeError):
    pass


class Collector:
    def __init__(self, strategy, rng, max_nodes=100000):
        self.strategy, self.rng, self.max_nodes = strategy, rng, max_nodes
        self.nodes = 0

    def visit(self):
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise NodeBudgetExceeded('Traversal budget exceeded; entire collection round must be discarded')

    def regrets(self, game, traverser, iteration):
        """Return utility and buffered targets; caller commits only completed rounds."""
        samples = []
        def walk(node):
            self.visit()
            if node.terminal:
                return node.utility(traverser)
            actor, obs = node.actor, node.observation()
            strategy = self.strategy(actor, obs)
            legal = np.flatnonzero(obs.mask)
            if actor != traverser:
                child = node.clone()
                child.step(int(self.rng.choice(len(strategy), p=strategy)))
                return walk(child)
            values = np.zeros(len(strategy))
            for action in legal:
                child = node.clone()
                child.step(int(action))
                values[action] = walk(child)
            expected = float(strategy @ values)
            target = np.where(obs.mask, values - expected, 0).astype(np.float32)
            samples.append(Sample(obs, target, float(iteration)))
            return expected
        utility = walk(game)
        return utility, samples

    def averages(self, game, iteration, exploration=0.2):
        """Full-support trajectory proposal; correct each prefix's action reach.

        Chance is sampled from the real deal distribution. Its reach factors are
        iteration-independent within an information set, so cancel in normalized
        behavioral averages. See docs/averaging.md for the derivation.
        """
        if not 0 < exploration <= 1:
            raise ValueError('Averaging proposal requires positive exploration')
        log_own = np.zeros(game.count)
        log_proposal = 0.0
        samples = []
        while not game.terminal:
            self.visit()
            actor, obs = game.actor, game.observation()
            strategy = self.strategy(actor, obs)
            weight = math.exp(math.log(iteration) + log_own[actor] - log_proposal)
            if not math.isfinite(weight):
                raise FloatingPointError('Averaging importance weight overflow; do not clip silently')
            samples.append(Sample(obs, strategy.astype(np.float32), weight))
            proposal = (1 - exploration) * strategy + exploration * obs.mask / obs.mask.sum()
            action = int(self.rng.choice(len(strategy), p=proposal))
            log_proposal += math.log(proposal[action])
            log_own[actor] += math.log(strategy[action]) if strategy[action] > 0 else -np.inf
            game.step(action)
        return samples


    def own_averages(self, game, iteration, target, others_call=0.5):
        """Low-variance averaging for one target player (schema-3 default).

        The target plays its own current strategy sigma_i, so its own reach needs
        no correction. Every other player follows a fixed, iteration-independent
        proposal: check/call with probability others_call, otherwise uniform over
        legal actions. For any history h in the target's information set I, the
        visit probability is pi_chance(h) * R_i(h) * Q_others(h), and Q_others does
        not depend on t. Summed over h in I this is R_i(I) * C(I) with C(I)
        constant across iterations, so storing sigma_i(I) with weight t targets
        sum_t t R_i(t,I) sigma_i(t,I) / sum_t t R_i(t,I) after normalization,
        with no importance weights at all. See docs/averaging.md.
        """
        if not 0 <= others_call < 1:
            raise ValueError('others_call must be in [0, 1) so every action keeps support')
        samples = []
        while not game.terminal:
            self.visit()
            actor, obs = game.actor, game.observation()
            if actor == target:
                strategy = self.strategy(actor, obs)
                samples.append(Sample(obs, strategy.astype(np.float32), float(iteration)))
                probabilities = strategy
            else:
                mask = np.asarray(obs.mask, dtype=np.float64)
                probabilities = (1 - others_call) * mask / mask.sum()
                if mask[1]:
                    probabilities[1] += others_call
                else:
                    probabilities = mask / mask.sum()
            game.step(int(self.rng.choice(len(probabilities), p=probabilities)))
        return samples


def neural_strategy(networks):
    def strategy(actor, observation):
        network = networks[actor]
        if network is None:
            return observation.mask / observation.mask.sum()
        return regret_match(network.values(observation), observation.mask)
    return strategy


def recommended_capacity(count, bytes_per_sample, ram_gb=16, reserve_gb=6):
    """Per-reservoir capacity so count advantage reservoirs plus one average reservoir
    fit in RAM, leaving reserve_gb for the OS, worker processes and fitting."""
    budget = (ram_gb - reserve_gb) * 2**30
    if budget <= 0 or bytes_per_sample <= 0:
        raise ValueError('Invalid memory budget')
    return int(budget // ((count + 1) * bytes_per_sample))
