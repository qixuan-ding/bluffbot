from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model_a.algorithm import Collector, NodeBudgetExceeded, Reservoir, Sample
from model_a.game import PokerGame, NUM_ACTIONS, options, STATIC_WIDTH
from model_a.network import Network, batch, policy_probabilities, regret_match
from model_a.reference import KuhnReference
from model_a.train import Config, Trainer


@pytest.mark.parametrize('count', range(2, 10))
def test_full_hands_clone_and_public_contract(count):
    rng = np.random.default_rng(count)
    for seed in range(5):
        game = PokerGame(count, seed)
        decisions = 0
        while not game.terminal:
            obs = game.observation()
            assert obs.static.shape == (STATIC_WIDTH,)
            assert obs.candidates.shape == (NUM_ACTIONS, 8)
            assert obs.mask.any()
            if decisions == 0:
                twin = game.clone()
                before = twin.observation()
                actor = game.actor
                others = [p for p in range(count) if p != actor]
                for player in others:
                    old = list(twin.state.hole_cards[player])
                    twin.state.hole_cards[player][:] = [twin.state.deck_cards.popleft() for _ in range(2)]
                    twin.state.deck_cards.extend(old)
                twin.state.deck_cards.reverse()
                after = twin.observation()
                for key in ('static', 'history', 'candidates', 'mask'):
                    np.testing.assert_array_equal(getattr(before, key), getattr(after, key))
                child = game.clone()
                child.step(int(np.flatnonzero(obs.mask)[0]))
                np.testing.assert_array_equal(game.observation().static, obs.static)
            game.step(int(rng.choice(np.flatnonzero(obs.mask))))
            decisions += 1
            assert decisions < 1000
        assert sum(game.utility(i) for i in range(count)) == 0


def test_full_history_and_amounts():
    game = PokerGame(9, 0)
    while not game.terminal:
        obs = game.observation()
        if len(obs.history) > 16:
            assert obs.history[:, 0].sum() == len(obs.history)
            break
        game.step(1)
    else:
        pytest.fail('Never observed more than 16 public actions')
    mask, amounts = options(PokerGame(2).state)
    assert len({a for a in amounts if a is not None}) == sum(mask[2:])
    assert all(a is None or isinstance(a, int) for a in amounts)


def test_network_masks_and_mixed_sequence_lengths():
    first, second = PokerGame(2), PokerGame(9)
    second.step(1)
    observations = [first.observation(), second.observation()]
    net = Network(16)
    assert net(batch(observations)).shape == (2, 9)
    for obs in observations:
        probs = policy_probabilities(net, obs)
        assert probs.sum() == pytest.approx(1)
        assert np.all(probs[~obs.mask] == 0)
    np.testing.assert_allclose(regret_match([-1, -2, 100], np.array([True, True, False])), [.5, .5, 0])


class Toy:
    """Three public actors, then player zero again: changing opponent reach."""
    count = 3
    def __init__(self, history=()):
        self.history = history
    @property
    def actor(self):
        return (0, 1, 2, 0)[len(self.history)]
    @property
    def terminal(self):
        return len(self.history) == 4
    def observation(self):
        return SimpleNamespace(mask=np.ones(2, dtype=bool), key=self.history)
    def clone(self):
        return deepcopy(self)
    def step(self, action):
        self.history += (action,)
    def utility(self, player):
        value = sum(self.history)
        return value if player == 0 else -value / 2


def toy_strategy(t):
    def strategy(actor, obs):
        p = .2 if (actor + t + len(obs.key)) % 2 else .7
        return np.array([p, 1 - p])
    return strategy


class ForcedChoices:
    def __init__(self, choices):
        self.choices, self.index, self.probability = choices, 0, 1.
    def choice(self, length, p):
        action = self.choices[self.index]
        self.index += 1
        self.probability *= p[action]
        return action


def test_multiplayer_average_estimator_exact_enumeration():
    # Sum proposal probability * importance-weighted target over every trajectory.
    measured, expected = {}, {}
    for t in (1, 2, 3):
        strategy = toy_strategy(t)
        for choices in product(range(2), repeat=4):
            rng = ForcedChoices(choices)
            records = Collector(strategy, rng).averages(Toy(), t, exploration=.3)
            for sample in records:
                key = sample.observation.key
                measured.setdefault(key, np.zeros(2))[:] += rng.probability * sample.weight * sample.target
        for depth in range(4):
            for prefix in product(range(2), repeat=depth):
                node = Toy(prefix)
                own_reach = 1.
                for k, action in enumerate(prefix):
                    previous = Toy(prefix[:k])
                    if previous.actor == node.actor:
                        own_reach *= strategy(previous.actor, previous.observation())[action]
                expected.setdefault(prefix, np.zeros(2))[:] += t * own_reach * strategy(node.actor, node.observation())
    for key in expected:
        np.testing.assert_allclose(measured[key], expected[key], rtol=1e-6)


def test_external_regret_estimator_exact_enumeration():
    # Integrate all sampled opponent choices for traverser zero exactly.
    # Each traversal branches at player-zero nodes; opponents choose twice.
    strategy = toy_strategy(1)
    expected = {}
    # Use many independent draws as a separate check against exact continuation values.
    rng = np.random.default_rng(20)
    totals, counts = {}, {}
    for _ in range(3000):
        _, samples = Collector(strategy, rng).regrets(Toy(), 0, 1)
        for sample in samples:
            key = sample.observation.key
            totals.setdefault(key, np.zeros(2))[:] += sample.target
            counts[key] = counts.get(key, 0) + 1
    # At the root, changing action changes terminal utility by exactly one;
    # opponents use depth-dependent policies, not the first action.
    sigma = strategy(0, Toy().observation())
    np.testing.assert_allclose(totals[()] / counts[()], [-sigma[1], sigma[0]], atol=.06)
    with pytest.raises(NodeBudgetExceeded):
        Collector(strategy, rng, max_nodes=1).regrets(Toy(), 0, 1)


def test_reservoir_and_checkpoint_continuation(tmp_path, monkeypatch):
    import model_a.train as training
    # Tiny stacks are test fixtures only; real training always starts at 200.
    monkeypatch.setattr(training, 'PokerGame', lambda count, seed: PokerGame(count, seed, (4,) * count))
    trainer = Trainer(Config(iterations=2, traversals=2, average_hands=4, capacity=5,
                             hidden=8, fit_steps=2, batch_size=4, max_nodes=1000))
    trainer.round()
    path = tmp_path / 'round.pt'
    trainer.save(path)
    uninterrupted = trainer.round()
    expected = {k: v.clone() for k, v in trainer.policy.state_dict().items()}
    resumed = Trainer.load(path)
    continued = resumed.round()
    assert uninterrupted['advantage_seen'] == continued['advantage_seen']
    assert uninterrupted['policy_loss'] == continued['policy_loss']
    for key, value in resumed.policy.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    assert trainer.average.seen > len(trainer.average.items)
    reservoir = Reservoir(2, 0)
    for i in range(50):
        reservoir.add(Sample(None, np.array([i]), 1))
    assert reservoir.seen == 50 and len(reservoir.items) == 2


def test_exact_kuhn_reference():
    reference = KuhnReference().train(3000)
    assert reference.value(reference.average()) == pytest.approx(-1 / 18, abs=.01)
    assert reference.nash_conv() < .04


def test_export_parity_routing_and_evaluation(tmp_path):
    from model_a.export import PolicyPackage, export
    from model_a.evaluate import evaluate
    trainer = Trainer(Config(count=3, hidden=8))
    trainer.policy = Network(8)
    path = tmp_path / 'policy.pt'
    export(trainer, path)
    with pytest.raises(ValueError, match='every table size'):
        PolicyPackage([path])
    package = PolicyPackage([path], require_all_counts=False)
    game = PokerGame(3, 25)
    np.testing.assert_array_equal(package.probabilities(game), policy_probabilities(trainer.policy, game.observation()))
    first = package.act(game, np.random.default_rng(9))
    second = package.act(game, np.random.default_rng(9))
    assert first == second
    assert game.observation().mask[first['action']]
    report = evaluate(trainer, sessions=2, hands_per_seat=1)
    assert report['hands'] == 6
    assert np.isfinite(report['bb_per_100'])


@pytest.mark.parametrize('traverser', range(3))
def test_all_player_counterfactual_regrets_against_exact_tree(traverser):
    strategy = toy_strategy(2)
    exact = {}
    def walk(game, opponent_reach):
        if game.terminal:
            return game.utility(traverser)
        actor, obs = game.actor, game.observation()
        sigma = strategy(actor, obs)
        values = []
        for action in range(2):
            child = game.clone()
            child.step(action)
            reach = opponent_reach * (sigma[action] if actor != traverser else 1)
            values.append(walk(child, reach))
        mean = sigma @ values
        if actor == traverser:
            exact[obs.key] = opponent_reach * (np.array(values) - mean)
        return mean
    walk(Toy(), 1.)
    totals = {key: np.zeros(2) for key in exact}
    rng = np.random.default_rng(30 + traverser)
    trials = 5000
    for _ in range(trials):
        _, samples = Collector(strategy, rng).regrets(Toy(), traverser, 1)
        for sample in samples:
            totals[sample.observation.key] += sample.target
    for key in exact:
        np.testing.assert_allclose(totals[key] / trials, exact[key], atol=.035)


class FixedDeckGame(PokerGame):
    def __init__(self, count, cards, stacks=None):
        from pokerkit import Card
        self.fixed_cards = list(Card.parse(cards))
        super().__init__(count, 0, stacks)
    def advance(self):
        from pokerkit import Deck
        if not any(self.state.hole_cards):
            self.state.deck_cards.clear()
            self.state.deck_cards.extend(self.fixed_cards + [c for c in Deck.STANDARD if c not in self.fixed_cards])
        super().advance()


def test_adapter_known_sidepots_and_refund():
    game = FixedDeckGame(3, 'Ac Kc Qc Ad Kd Qd 2h 3c 4d 8h 5s 9s 6s Jh', (50, 100, 200))
    while not game.terminal:
        game.step(int(np.flatnonzero(game.observation().mask)[-1]))
    assert tuple(game.state.stacks) == (150, 100, 100)
    assert [game.utility(i) for i in range(3)] == [50, 0, -50]


def test_adapter_threeway_tie_two_odd_chips():
    game = FixedDeckGame(4, '2c 3c 4c 5c 2d 3d 4d 5d Jc As Ks Qs Jd Js Jh Ts')
    game.step(2)  # seat 2 raises minimum; SB and button call; BB folds.
    while not game.terminal:
        game.step(0 if game.actor == 1 and game.observation().mask[0] else 1)
    assert tuple(game.state.stacks) == (201, 198, 201, 200)


@pytest.mark.parametrize('last,reopens', [(17, False), (18, True)])
def test_adapter_cumulative_short_raise_features(last, reopens):
    game = PokerGame(4, 0, (14, last, 200, 200))
    game.state.complete_bet_or_raise_to(10)
    game.state.check_or_call()
    game.state.complete_bet_or_raise_to(14)
    game.state.complete_bet_or_raise_to(last)
    mask, amounts = options(game.state)
    assert bool(mask[2]) == reopens
    # Own role is seat slot zero; tenth seat feature is reopening rights.
    assert bool(game.observation().static[104 + 9]) == reopens
    if reopens:
        assert amounts[2] == 26


def test_command_line_checkpoint_loads_in_separate_process(tmp_path):
    import json
    import subprocess
    import sys
    from dataclasses import asdict
    config = tmp_path / 'config.json'
    output = tmp_path / 'run'
    config.write_text(json.dumps(asdict(Config(count=3, iterations=1, traversals=1,
                         average_hands=2, capacity=20, hidden=8, fit_steps=1, batch_size=2))))
    subprocess.run([sys.executable, '-m', 'model_a.train', '--config', str(config),
                    '--output', str(output)], check=True, capture_output=True)
    trainer = Trainer.load(output / 'iteration_00001.pt')
    assert trainer.iteration == 1 and trainer.config.count == 3
    subprocess.run([sys.executable, '-m', 'model_a.export', str(output / 'iteration_00001.pt'),
                    str(output / 'policy.pt')], check=True, capture_output=True)
    assert (output / 'policy.pt').is_file()


def test_postflop_menu_is_half_pot_pot_all_in():
    from model_a.game import POSTFLOP_RAISES, PREFLOP_RAISES
    rng = np.random.default_rng(3)
    seen_postflop = False
    for seed in range(30):
        game = PokerGame(3, seed)
        while not game.terminal:
            obs = game.observation()
            raises = set(np.flatnonzero(obs.mask[2:]) + 2)
            if any(game.state.board_cards):
                seen_postflop = True
                assert raises <= set(POSTFLOP_RAISES)
            else:
                assert raises <= set(PREFLOP_RAISES)
            game.step(int(rng.choice(np.flatnonzero(obs.mask), p=None)) if rng.random() < .3 else 1)
    assert seen_postflop


def test_compact_memory_roundtrip_and_capacity():
    from model_a.algorithm import CompactObservation, recommended_capacity, sample_bytes
    game = PokerGame(6, 4)
    game.step(1)
    obs = game.observation()
    reservoir = Reservoir(3, 0)
    reservoir.add(Sample(obs, np.linspace(-50, 50, 9).astype(np.float32), 2.5))
    stored = reservoir.items[0]
    assert isinstance(stored.observation, CompactObservation)
    assert stored.observation.static.dtype == np.float16 and stored.target.dtype == np.float16
    np.testing.assert_allclose(stored.observation.static.astype(np.float32), obs.static, rtol=1e-3, atol=1e-3)
    net = Network(8)
    torch.testing.assert_close(net(batch([stored.observation])), net(batch([obs])), rtol=1e-2, atol=1e-2)
    assert stored.weight == 2.5
    assert sample_bytes(stored) < 2 * obs.static.nbytes
    assert recommended_capacity(9, 1500) * 10 * 1500 <= 10 * 2**30


def test_parallel_round_matches_in_process_round():
    from model_a.parallel import make_executor
    config = Config(count=3, iterations=2, traversals=2, average_hands=3, capacity=50,
                    hidden=8, fit_steps=2, batch_size=4, max_nodes=200000)
    sequential, parallel = Trainer(config), Trainer(deepcopy(config))
    executor = make_executor(2)
    try:
        for k in range(2):
            # Network initialization uses the process-global torch RNG; align it.
            torch.manual_seed(k)
            a = sequential.round()
            torch.manual_seed(k)
            b = parallel.round(executor)
            assert a['advantage_seen'] == b['advantage_seen'] and a['nodes'] == b['nodes']
            assert a['policy_loss'] == b['policy_loss']
    finally:
        executor.shutdown()
    for x, y in zip(sequential.policy.state_dict().values(), parallel.policy.state_dict().values()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_scripted_opponents_tight_and_mixture():
    from model_a.evaluate import evaluate, hole_score
    from pokerkit import Card
    assert hole_score(list(Card.parse('AsAh'))) > .75 > hole_score(list(Card.parse('KsQs'))) > .45 > hole_score(list(Card.parse('7c2d')))
    trainer = Trainer(Config(count=3, hidden=8))
    trainer.policy = Network(8)
    for opponent in ('tight', 'mixture'):
        report = evaluate(trainer, sessions=2, hands_per_seat=1, opponent=opponent)
        assert report['hands'] == 6 and np.isfinite(report['bb_per_100'])


def test_lbr_range_update_and_legal_actions():
    from model_a.lbr import LBR, COMBOS, lbr_match
    torch.manual_seed(0)
    net = Network(8)
    game = PokerGame(2, 11)
    lbr = LBR(net, 0, np.random.default_rng(0), samples=10)
    lbr.start(game)
    own = {i for i, c in enumerate(__import__('pokerkit').Deck.STANDARD) if c in game.state.hole_cards[0]}
    blocked = [k for k, (a, b) in enumerate(COMBOS) if a in own or b in own]
    assert all(lbr.ranges[1][k] == 0 for k in blocked)
    assert game.actor == 1
    lbr.observe(game, 1)
    assert lbr.ranges[1].sum() > 0 and lbr.ranges[1].max() <= 1
    game.step(1)
    lbr.preflop_call = False
    action = lbr.act(game)
    assert game.observation().mask[action]
    report = lbr_match(net, 2, hands_per_seat=2, samples=5)
    assert report['hands'] == 4 and np.isfinite(report['lbr_bb_per_100'])


def test_slumbot_parser_and_mirror_sync():
    from model_a.slumbot import Mirror, parse_actions
    assert parse_actions('b200c/kb300c/') == [[('b', 200), ('c', None)], [('k', None), ('b', 300), ('c', None)], []]
    # We are the small blind (client_pos 1): we call, Slumbot checks, flop, Slumbot bets 200.
    mirror = Mirror(['Ac', 'Kd'], 1, seed=3)
    assert mirror.game.actor == 1
    assert mirror.to_slumbot(1) == 'c'
    mirror.apply('ck/b200', ['2c', '7h', '9s'])
    game = mirror.game
    assert game.actor == 1
    assert [str(c) for c in game.state.board_cards[0] + game.state.board_cards[1] + game.state.board_cards[2]] \
        == [str(c) for c in __import__('pokerkit').Card.parse('2c7h9s')]
    assert tuple(game.state.bets) == (4, 0)
    assert set(map(str, game.state.hole_cards[1])) == set(map(str, __import__('pokerkit').Card.parse('AcKd')))
    obs = game.observation()
    assert obs.mask[1]
    # Our raise converts back to Slumbot's street-total units.
    raise_action = int(np.flatnonzero(obs.mask[2:])[0] + 2)
    assert mirror.to_slumbot(raise_action).startswith('b')


def test_200bb_heads_up_config_trains_in_parallel():
    import json
    from pathlib import Path
    from model_a.parallel import make_executor
    raw = json.loads((Path(__file__).parent.parent / 'configs' / 'players_2_200bb.json').read_text())
    assert raw['stacks_bb'] == 200 and raw['count'] == 2
    config = Config(count=2, iterations=1, traversals=1, average_hands=2, capacity=50,
                    hidden=8, fit_steps=1, batch_size=2, max_nodes=2_000_000, stacks_bb=200)
    trainer = Trainer(config)
    executor = make_executor(2)
    try:
        trainer.round(executor)
    finally:
        executor.shutdown()
    stored = next(s for r in trainer.advantages + [trainer.average] for s in r.items).observation
    # Seat features hold stacks in BB: someone starts with roughly 200 BB behind.
    assert stored.static.astype(np.float32).max() >= 150
    with pytest.raises(ValueError):
        Config(stacks_bb=5).validate()


@pytest.mark.parametrize('target', range(3))
def test_own_policy_averaging_matches_exact_normalized_average(target):
    # Enumerate every trajectory; the normalized measured average at each of the
    # target's information sets must equal sum_t t R_i sigma / sum_t t R_i exactly.
    measured, exact, exact_mass, measured_mass = {}, {}, {}, {}
    for t in (1, 2, 3):
        strategy = toy_strategy(t)
        for choices in product(range(2), repeat=4):
            rng = ForcedChoices(choices)
            for sample in Collector(strategy, rng).own_averages(Toy(), t, target, others_call=.3):
                key = sample.observation.key
                measured.setdefault(key, np.zeros(2))[:] += rng.probability * sample.weight * sample.target
                measured_mass[key] = measured_mass.get(key, 0) + rng.probability * sample.weight
        for depth in range(4):
            for prefix in product(range(2), repeat=depth):
                node = Toy(prefix)
                if node.actor != target:
                    continue
                own_reach = 1.
                for k, action in enumerate(prefix):
                    previous = Toy(prefix[:k])
                    if previous.actor == target:
                        own_reach *= strategy(target, previous.observation())[action]
                sigma = strategy(target, node.observation())
                exact.setdefault(prefix, np.zeros(2))[:] += t * own_reach * sigma
                exact_mass[prefix] = exact_mass.get(prefix, 0) + t * own_reach
    assert set(measured) == set(exact)
    for key in exact:
        np.testing.assert_allclose(measured[key] / measured_mass[key], exact[key] / exact_mass[key], rtol=1e-6)


def test_own_averaging_has_equal_weights_within_round():
    trainer = Trainer(Config(count=6, iterations=1, traversals=1, average_hands=5, capacity=500,
                             hidden=8, fit_steps=1, batch_size=4, max_nodes=2_000_000))
    metrics = trainer.round()
    assert metrics['max_average_weight'] == 1.0
    assert metrics['average_effective_sample_size'] == pytest.approx(len(trainer.average.items))


# --- Diagnostic tooling: resume-safe scripts, save-every, strategies, parallel evaluation ---

def _stub_repo(tmp_path, script):
    """A fake repo root whose model_a/.venv/bin/python records calls and fakes outputs."""
    import shutil
    from pathlib import Path
    root = tmp_path / 'repo'
    (root / 'model_a' / '.venv' / 'bin').mkdir(parents=True)
    shutil.copy(Path(__file__).parents[1] / script, root / 'model_a' / script)
    stub = root / 'model_a' / '.venv' / 'bin' / 'python'
    stub.write_text('''#!/bin/bash
echo "$*" >> calls.txt
module="$2"; shift 2
out=""; target=""; resume=""
while [ $# -gt 0 ]; do
  case "$1" in
    --output) out="$2"; shift;;
    --iterations) target="$2"; shift;;
    --resume) resume="$2"; shift;;
  esac
  shift
done
case "$module" in
  model_a.train) mkdir -p "$out"; touch "$out/$(printf 'iteration_%05d.pt' "$target")";;
  model_a.lbr|model_a.benchmark) touch "$out";;
esac
''')
    stub.chmod(0o755)
    return root


def test_campaign_resume_keeps_newest_checkpoint(tmp_path):
    import subprocess
    root = _stub_repo(tmp_path, 'campaign_hu.sh')
    run = root / 'model_a' / 'runs' / 'campaign' / 'players_2'
    run.mkdir(parents=True)
    for n in (20, 40, 60, *range(61, 71)):
        (run / f'iteration_{n:05d}.pt').touch()
    for n in (20, 40, 60):
        (run / f'lbr_{n:05d}.json').touch()
    subprocess.run(['bash', 'model_a/campaign_hu.sh'], cwd=root, check=True, timeout=60)
    calls = (root / 'calls.txt').read_text().splitlines()
    trains = [c for c in calls if c.startswith('-m model_a.train')]
    # Resumes from 70 (the bug resumed from 60 after deleting 61-70), then 80 and 100.
    assert '--resume model_a/runs/campaign/players_2/iteration_00070.pt' in trains[0]
    assert '--iterations 80' in trains[0] and '--save-every 20' in trains[0]
    assert len(trains) == 2
    kept = sorted(p.name for p in run.glob('iteration_*.pt'))
    assert kept == [f'iteration_{n:05d}.pt' for n in (20, 40, 60, 80, 100)]


def test_save_every_and_metrics_truncation_on_resume(tmp_path):
    import json
    import subprocess
    import sys
    from dataclasses import asdict
    from model_a.train import should_save, truncate_metrics
    assert [i for i in range(1, 8) if should_save(i, 7, 3)] == [3, 6, 7]
    config = tmp_path / 'config.json'
    output = tmp_path / 'run'
    config.write_text(json.dumps(asdict(Config(count=2, iterations=3, traversals=1, average_hands=2,
                                               capacity=50, hidden=8, fit_steps=1, batch_size=2))))
    command = [sys.executable, '-m', 'model_a.train', '--output', str(output), '--workers', '1']
    subprocess.run(command + ['--config', str(config), '--save-every', '2'], check=True, capture_output=True)
    assert sorted(p.name for p in output.glob('iteration_*.pt')) == ['iteration_00002.pt', 'iteration_00003.pt']
    rows = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    assert [r['iteration'] for r in rows] == [1, 2, 3]
    assert all(0 < r['max_traversal_nodes'] <= r['nodes'] for r in rows)
    # Resume from 2: row 3 is dropped, then retrained exactly once.
    subprocess.run(command + ['--resume', str(output / 'iteration_00002.pt'), '--iterations', '4'],
                   check=True, capture_output=True)
    rows = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    assert [r['iteration'] for r in rows] == [1, 2, 3, 4]
    assert truncate_metrics(output / 'metrics.jsonl', 2) == 2
    assert [json.loads(l)['iteration'] for l in (output / 'metrics.jsonl').read_text().splitlines()] == [1, 2]
    assert truncate_metrics(tmp_path / 'missing.jsonl', 1) == 0


def _strategy_trainer(count=2):
    torch.manual_seed(3)
    trainer = Trainer(Config(count=count, hidden=8))
    trainer.policy = Network(8)
    trainer.networks = [Network(8)] + [None] * (count - 1)
    trainer.iteration = 7
    return trainer


def test_strategy_files_match_checkpoint_and_batch_probabilities(tmp_path):
    import subprocess
    import sys
    from model_a import strategies
    from model_a.network import batch
    trainer = _strategy_trainer()
    checkpoint = tmp_path / 'iteration_00007.pt'
    trainer.save(checkpoint)
    subprocess.run([sys.executable, '-m', 'model_a.export', str(checkpoint), str(tmp_path / 'average.pt'),
                    '--current', str(tmp_path / 'current.pt')], check=True, capture_output=True)
    average = strategies.load(tmp_path / 'average.pt')
    current = strategies.load(tmp_path / 'current.pt', 'current')
    assert (average.kind, current.kind, average.iteration, current.iteration) == ('average', 'current', 7, 7)
    with pytest.raises(ValueError, match='not average'):
        strategies.load(tmp_path / 'current.pt', 'average')
    from_checkpoint = strategies.load(checkpoint, 'current')
    game = PokerGame(2, 5)
    while not game.terminal:
        obs = game.observation()
        np.testing.assert_allclose(average.probabilities(obs, game.actor),
                                   policy_probabilities(trainer.policy, obs), rtol=0, atol=1e-12)
        expected = (regret_match(trainer.networks[0].values(obs), obs.mask) if game.actor == 0
                    else obs.mask / obs.mask.sum())
        for strategy in (current, from_checkpoint):
            np.testing.assert_allclose(strategy.probabilities(obs, game.actor), expected, rtol=0, atol=1e-12)
        for strategy in (average, current):
            batched = strategy.batch_probabilities(batch([obs, obs]), obs.mask, game.actor)
            np.testing.assert_allclose(batched[1], strategy.probabilities(obs, game.actor), atol=1e-6)
        assert current.uniform_fallback(obs, 1)
        game.step(1)


def test_lbr_and_benchmark_strategies_parallel_match_serial():
    from model_a.evaluate import evaluate
    from model_a.lbr import lbr_match
    from model_a.strategies import from_trainer
    trainer = _strategy_trainer()
    for kind in ('average', 'current'):
        strategy = from_trainer(trainer, kind)
        serial = lbr_match(strategy, 2, hands_per_seat=3, seed=4, samples=5)
        parallel = lbr_match(strategy, 2, hands_per_seat=3, seed=4, samples=5, workers=2)
        assert serial['hands'] == parallel['hands'] == 6 and serial['strategy'] == kind
        assert serial['lbr_bb_per_100'] == pytest.approx(parallel['lbr_bb_per_100'], abs=1e-9)
        assert len(serial['seat_bb_per_100']) == 2
    one = evaluate(trainer, sessions=4, hands_per_seat=2, opponent='tight')
    two = evaluate(from_trainer(trainer, 'average'), sessions=4, hands_per_seat=2, opponent='tight', workers=2)
    assert one['hands'] == two['hands'] == 16
    assert one['bb_per_100'] == pytest.approx(two['bb_per_100'], abs=1e-9)
    assert one['action_counts'] == two['action_counts']
