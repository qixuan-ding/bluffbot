"""Run after the multiplayer rule gate: train, reload, and evaluate all sizes."""

import json

import pytest

from ppo_poc.evaluate import compare
from ppo_poc.train import train


def test_multiplayer_self_play_and_evaluation_cover_each_table_size(tmp_path):
    output = train(
        decisions=256, seed=29, output=tmp_path / "all_sizes",
        player_counts=list(range(2, 10)), session_hands=2,
        self_play=True, checkpoint_interval=64, checkpoint_probability=0.5,
        max_checkpoints=2, n_steps=32, batch_size=16, n_epochs=1,
        policy_layers=[32], value_layers=[32],
    )
    summary = json.loads((output / "training_summary.json").read_text())
    config = json.loads((output / "training_config.json").read_text())
    assert config["player_counts"] == list(range(2, 10))
    assert config["session_hands"] == 2
    assert set(summary["hands_by_player_count"]) == {str(n) for n in range(2, 10)}
    assert sum(summary["hands_by_player_count"].values()) == summary["completed_hands"]
    assert sum(summary["learner_decisions_by_player_count"].values()) == summary["learner_decisions"]
    assert sum(summary["profit_bb_by_player_count"].values()) == summary["training_profit_bb"]
    assert summary["checkpoint_hands"] > 0
    assert summary["checkpoint_seats"] >= summary["checkpoint_hands"]
    assert sum(summary["opponent_seats"].values()) == sum(
        (int(n) - 1) * hands for n, hands in summary["hands_by_player_count"].items()
    )
    report = compare(
        [output / "untrained.zip", output / "trained.zip"],
        sessions=2, hands=10, seed=2000, player_counts=list(range(2, 10)),
        opponents=["check_call", "heldout_mixture"],
    )
    assert report["evaluation_parameters"]["player_counts"] == list(range(2, 10))
    assert len(report["paired_differences"]) == 16
    for results in report["checkpoints"].values():
        assert {(row["player_count"], row["opponent"]) for row in results} == {
            (n, name) for n in range(2, 10) for name in ("check_call", "heldout_mixture")
        }
        for row in results:
            assert row["illegal_action_rate"] == 0
            assert len(row["session_bb_per_100"]) == 2
            assert sum(p["hands"] for p in row["positions"].values()) == 20
            assert sum(p["hands"] for p in row["positions_from_button"].values()) == 20
            assert sum(row["action_counts"].values()) == row["learner_decisions"]


@pytest.mark.parametrize("counts", [[], [1], [10], [2, 2]])
def test_invalid_training_sizes_fail_before_creating_output(tmp_path, counts):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        train(player_counts=counts, output=output)
    assert not output.exists()
