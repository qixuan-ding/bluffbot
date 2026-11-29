"""Frozen policies, independent random streams, and per-hand population use."""

import json
from pathlib import Path
import random
import shutil

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
import torch

from ppo_poc.env import HeadsUpEnv
from ppo_poc.self_play import CheckpointOpponent, CheckpointPool
from ppo_poc.train import train


@pytest.fixture
def saved_policy(tmp_path):
    torch.set_num_threads(1)
    env = HeadsUpEnv()
    model = MaskablePPO(
        "MultiInputPolicy", env, n_steps=16, batch_size=8,
        policy_kwargs={"net_arch": {"pi": [32], "vf": [32]}},
        seed=123, device="cpu",
    )
    path = tmp_path / "old_policy.zip"
    model.save(path)
    yield model, path
    env.close()


def test_checkpoint_loading_and_action_sampling_preserve_global_rngs(saved_policy):
    _, path = saved_policy
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    opponent = CheckpointOpponent(path)
    env = HeadsUpEnv()
    obs, _ = env.reset(seed=42)
    # Reset/dealing may itself use engine randomness; isolate the policy check.
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)
    rng = np.random.default_rng(77)
    opponent.choose_action(obs, env.action_masks(), rng)
    assert random.getstate() == python_state
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy_state[0]
    np.testing.assert_array_equal(current_numpy[1], numpy_state[1])
    assert current_numpy[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_checkpoint_loading_itself_does_not_reseed_learner(saved_policy):
    _, path = saved_policy
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    expected_python = random.getstate()
    expected_numpy = np.random.get_state()
    expected_torch = torch.get_rng_state().clone()
    CheckpointOpponent(path)
    assert random.getstate() == expected_python
    np.testing.assert_array_equal(np.random.get_state()[1], expected_numpy[1])
    assert np.random.get_state()[2:] == expected_numpy[2:]
    assert torch.equal(torch.get_rng_state(), expected_torch)


def test_checkpoint_weights_are_frozen_and_independent_of_learner(saved_policy):
    learner, path = saved_policy
    opponent = CheckpointOpponent(path)
    before = {key: value.clone() for key, value in opponent.policy.state_dict().items()}
    assert not opponent.policy.training
    assert all(not p.requires_grad for p in opponent.policy.parameters())
    learner.learn(32)
    assert any(not torch.equal(before[key], value)
               for key, value in learner.policy.state_dict().items())
    assert all(torch.equal(before[key], value)
               for key, value in opponent.policy.state_dict().items())


def test_checkpoint_masks_actions_and_uses_supplied_seed(saved_policy):
    _, path = saved_policy
    opponent = CheckpointOpponent(path)
    env = HeadsUpEnv()
    obs, _ = env.reset(seed=1)
    mask = np.array([True, True, False, False, False, False])
    def sample(seed):
        rng = np.random.default_rng(seed)
        return [opponent.choose_action(obs, mask, rng) for _ in range(100)]
    actions = sample(123)
    assert actions == sample(123)
    assert set(actions) == {0, 1}


def test_pool_warmup_probabilities_and_capacity(saved_policy, tmp_path):
    _, path = saved_policy
    rng = np.random.default_rng(17)
    pool = CheckpointPool(checkpoint_probability=1, max_checkpoints=2)
    assert all(not isinstance(pool.sample(rng), CheckpointOpponent) for _ in range(10))
    for i in range(3):
        copy = tmp_path / f"snapshot_{i}.zip"
        shutil.copyfile(path, copy)
        pool.add_checkpoint(copy, i * 100)
    assert len(pool.checkpoints) == 2
    assert len(pool.manifest) == 3
    assert all(isinstance(pool.sample(rng), CheckpointOpponent) for _ in range(10))
    assert {bot.name for bot in pool.checkpoints} == {"checkpoint:snapshot_1", "checkpoint:snapshot_2"}
    assert all(Path(row["path"]).is_file() for row in pool.manifest)
    pool.checkpoint_probability = 0
    assert all(not isinstance(pool.sample(rng), CheckpointOpponent) for _ in range(10))
    pool.checkpoint_probability = 0.5
    counts = sum(isinstance(pool.sample(rng), CheckpointOpponent) for _ in range(1000))
    assert 430 < counts < 570


def test_opponent_remains_fixed_when_pool_changes_mid_hand(saved_policy, tmp_path):
    _, path = saved_policy
    pool = CheckpointPool(checkpoint_probability=1, max_checkpoints=1)
    pool.add_checkpoint(path, 0)
    env = HeadsUpEnv(opponent_sampler=pool)
    env.reset(seed=8)
    selected = env.opponent
    copy = tmp_path / "replacement.zip"
    shutil.copyfile(path, copy)
    pool.add_checkpoint(copy, 100)
    assert selected not in pool.checkpoints
    assert env.opponent is selected
    rng = np.random.default_rng(4)
    for _ in range(200):
        action = int(rng.choice(np.flatnonzero(env.action_masks())))
        _, reward, done, _, info = env.step(action)
        assert env.opponent is selected
        if done:
            assert sum(info["final_stacks"]) == 400
            assert info["opponent_checkpoint"] == selected.checkpoint
            assert reward == info["profit_bb"]
            break
    else:
        pytest.fail("Self-play hand did not settle.")
    env.reset()
    assert env.opponent is pool.checkpoints[0]


def test_small_self_play_run_saves_snapshots_and_faces_them(tmp_path):
    output = train(
        decisions=160, seed=24, output=tmp_path / "self_play",
        policy_layers=[32], value_layers=[32], n_steps=32, batch_size=16,
        n_epochs=1, self_play=True, checkpoint_interval=32,
        checkpoint_probability=1, max_checkpoints=2,
    )
    summary = json.loads((output / "training_summary.json").read_text())
    manifest = json.loads((output / "checkpoint_manifest.json").read_text())
    assert summary["self_play"]
    assert summary["checkpoint_hands"] > 0
    assert summary["snapshots_saved"] == len(manifest) >= 3
    assert summary["active_checkpoints"] == 2
    assert sum(summary["opponent_hands"].values()) == summary["completed_hands"]
    assert summary["interface_steps"] == summary["learner_decisions"] + summary["zero_decision_hands"]
    assert all(row["learner_decisions"] <= summary["learner_decisions"] for row in manifest)
    from ppo_poc.evaluate import compare
    report = compare([output / "untrained.zip", output / "trained.zip"],
                     sessions=2, hands=10, opponents=["tight"])
    assert all(result["illegal_action_rate"] == 0
               for results in report["checkpoints"].values() for result in results)


@pytest.mark.parametrize("settings", [
    {"checkpoint_interval": 0}, {"checkpoint_probability": 1.1}, {"max_checkpoints": 0},
])
def test_invalid_self_play_settings_fail_before_creating_run(tmp_path, settings):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        train(self_play=True, output=output, **settings)
    assert not output.exists()
