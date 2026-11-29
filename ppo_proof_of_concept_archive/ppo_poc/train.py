"""Reproducible 2–9 player MaskablePPO with optional checkpoint self-play."""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import torch

from .env import PokerEnv, validate_player_counts
from .opponents import OPPONENT_NAMES
from .self_play import CheckpointPool


class PokerCounters(BaseCallback):
    """Count actual poker decisions separately from Gym interface steps."""

    def __init__(self):
        super().__init__()
        self.learner_decisions = 0
        self.completed_hands = 0
        self.zero_decision_hands = 0
        self.profit_bb = 0.0
        self.opponent_hands = {}
        self.checkpoint_hands = 0
        self.checkpoint_seats = 0
        self.opponent_seats = {}
        self.hands_by_player_count = {}
        self.decisions_by_player_count = {}
        self.profit_by_player_count = {}

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            self.learner_decisions += int(info["learner_acted"])
            count = str(info["player_count"])
            self.decisions_by_player_count[count] = (
                self.decisions_by_player_count.get(count, 0) + int(info["learner_acted"])
            )
            if done:
                self.completed_hands += 1
                self.zero_decision_hands += int(info["learner_decisions"] == 0)
                self.profit_bb += info["profit_bb"]
                name = info["opponent"]
                self.opponent_hands[name] = self.opponent_hands.get(name, 0) + 1
                checkpoints = sum(path is not None for path in info["opponent_checkpoints"])
                self.checkpoint_hands += int(checkpoints > 0)
                self.checkpoint_seats += checkpoints
                for opponent in info["opponents"]:
                    self.opponent_seats[opponent] = self.opponent_seats.get(opponent, 0) + 1
                self.hands_by_player_count[count] = self.hands_by_player_count.get(count, 0) + 1
                self.profit_by_player_count[count] = (
                    self.profit_by_player_count.get(count, 0.0) + info["profit_bb"]
                )
        return True

    def _on_rollout_end(self):
        self.logger.record("poker/learner_decisions", self.learner_decisions)
        self.logger.record("poker/completed_hands", self.completed_hands)
        self.logger.record("poker/zero_decision_hands", self.zero_decision_hands)
        self.logger.record("poker/profit_bb", self.profit_bb)
        self.logger.record("poker/checkpoint_hands", self.checkpoint_hands)
        for count, hands in self.hands_by_player_count.items():
            self.logger.record(f"tables/{count}_players/hands", hands)
            self.logger.record(f"tables/{count}_players/profit_bb", self.profit_by_player_count[count])
            self.logger.record(f"tables/{count}_players/decisions", self.decisions_by_player_count[count])


def train(
    decisions=10_000,
    seed=7,
    output=None,
    *,
    opponent="mixture",
    policy_layers=(128, 128),
    value_layers=(128, 128),
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    n_epochs=10,
    gamma=1.0,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    self_play=False,
    checkpoint_interval=10_000,
    checkpoint_probability=0.5,
    max_checkpoints=8,
    player_counts=(2,),
    session_hands=90,
):
    """Train complete rollout batches until at least `decisions` poker decisions.

    The target can be exceeded by one rollout. Keeping the final rollout whole
    ensures its collected transitions are used in an optimizer update.
    """
    if decisions < 1:
        raise ValueError("decisions must be positive.")
    player_counts = validate_player_counts(player_counts)
    if not isinstance(session_hands, int) or session_hands < 1:
        raise ValueError("session_hands must be a positive integer.")
    if not isinstance(checkpoint_interval, int) or checkpoint_interval < 1:
        raise ValueError("checkpoint_interval must be a positive integer.")
    if not 0 <= checkpoint_probability <= 1:
        raise ValueError("checkpoint_probability must be between zero and one.")
    if not isinstance(max_checkpoints, int) or max_checkpoints < 1:
        raise ValueError("max_checkpoints must be a positive integer.")
    if n_steps < 2 or batch_size < 2 or batch_size > n_steps:
        raise ValueError("Require 2 <= batch_size <= n_steps.")
    if n_steps % batch_size:
        raise ValueError("batch_size must divide n_steps evenly.")
    if n_epochs < 1 or learning_rate <= 0:
        raise ValueError("n_epochs and learning_rate must be positive.")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be between zero and one.")
    if clip_range <= 0 or ent_coef < 0:
        raise ValueError("clip_range must be positive and ent_coef nonnegative.")
    if not policy_layers or not value_layers or not all(
        isinstance(width, int) and width > 0
        for width in (*policy_layers, *value_layers)
    ):
        raise ValueError("Network layers must contain positive integer widths.")
    parameters = {
        "decisions": decisions,
        "seed": seed,
        "opponent": opponent,
        "policy_layers": list(policy_layers),
        "value_layers": list(value_layers),
        "learning_rate": learning_rate,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": n_epochs,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_range": clip_range,
        "ent_coef": ent_coef,
        "self_play": self_play,
        "checkpoint_interval": checkpoint_interval,
        "checkpoint_probability": checkpoint_probability,
        "max_checkpoints": max_checkpoints,
        "player_counts": list(player_counts),
        "session_hands": session_hands,
    }
    output = Path(output or f"runs/model_a_{datetime.now():%Y%m%d_%H%M%S_%f}")
    output.mkdir(parents=True, exist_ok=False)
    # A small feedforward network usually needs just one CPU thread here.
    torch.set_num_threads(1)
    (output / "training_config.json").write_text(json.dumps(parameters, indent=2) + "\n")
    pool = None
    if self_play:
        scripted_names = OPPONENT_NAMES if opponent == "mixture" else (opponent,)
        pool = CheckpointPool(scripted_names, checkpoint_probability, max_checkpoints)
    env = PokerEnv(opponent=opponent, opponent_sampler=pool,
                   player_counts=player_counts, session_hands=session_hands)
    model = MaskablePPO(
        "MultiInputPolicy",
        env,
        policy_kwargs={"net_arch": {"pi": list(policy_layers), "vf": list(value_layers)}},
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        # The objective is undiscounted net chips over a finite, complete hand.
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        tensorboard_log=str(output / "tensorboard"),
        seed=seed,
        device="cpu",
        verbose=0,
    )
    # Reuse one logger across learn() calls. Otherwise each rollout's next
    # learn() call replaces the logger before optimizer diagnostics are saved.
    logger = configure(str(output / "tensorboard"), ["tensorboard"])
    model.set_logger(logger)
    model.save(output / "untrained")
    counters = PokerCounters()
    next_checkpoint = checkpoint_interval
    started = perf_counter()
    try:
        while counters.learner_decisions < decisions:
            model.learn(
                total_timesteps=model.n_steps,
                callback=counters,
                reset_num_timesteps=False,
                tb_log_name="model_a",
            )
            model.logger.dump(step=model.num_timesteps)
            if pool is not None and counters.learner_decisions >= next_checkpoint:
                checkpoint = output / "checkpoints" / f"policy_{counters.learner_decisions:09d}.zip"
                checkpoint.parent.mkdir(exist_ok=True)
                model.save(checkpoint)
                pool.add_checkpoint(checkpoint, counters.learner_decisions)
                (output / "checkpoint_manifest.json").write_text(
                    json.dumps(pool.manifest, indent=2) + "\n"
                )
                # Snapshot after a full rollout/update; do not invent duplicate
                # snapshots when one rollout crosses several small intervals.
                next_checkpoint = (
                    counters.learner_decisions // checkpoint_interval + 1
                ) * checkpoint_interval
            if model.num_timesteps % 2048 == 0:
                print(
                    f"{counters.learner_decisions:,} learner decisions; "
                    f"{counters.completed_hands:,} complete hands",
                    flush=True,
                )
        model.save(output / "trained")
        # Verify the saved artifact can produce a legal masked prediction.
        restored = MaskablePPO.load(output / "trained", device="cpu")
        for count in player_counts:
            check_env = PokerEnv(player_count=count, opponent="mixture")
            observation, _ = check_env.reset(seed=seed + 1)
            mask = check_env.action_masks()
            action, _ = restored.predict(observation, action_masks=mask)
            if not mask[int(action)]:
                raise RuntimeError("Reloaded policy selected an illegal action.")
            check_env.close()
    finally:
        env.close()
        logger.close()

    elapsed = perf_counter() - started
    summary = {
        "seed": seed,
        "requested_learner_decisions": decisions,
        "learner_decisions": counters.learner_decisions,
        "interface_steps": model.num_timesteps,
        "completed_hands": counters.completed_hands,
        "zero_decision_hands": counters.zero_decision_hands,
        "training_profit_bb": counters.profit_bb,
        "elapsed_seconds": elapsed,
        "learner_decisions_per_second": counters.learner_decisions / elapsed,
        "opponents": [bot.name for bot in env._opponent_pool],
        "network": {"policy": list(policy_layers), "value": list(value_layers)},
        "gamma": gamma,
        "training_parameters": parameters,
        "self_play": self_play,
        "checkpoint_hands": counters.checkpoint_hands,
        "opponent_hands": counters.opponent_hands,
        "snapshots_saved": len(pool.manifest) if pool is not None else 0,
        "active_checkpoints": len(pool.checkpoints) if pool is not None else 0,
        "player_counts": list(player_counts),
        "session_hands": session_hands,
        "hands_by_player_count": counters.hands_by_player_count,
        "learner_decisions_by_player_count": counters.decisions_by_player_count,
        "profit_bb_by_player_count": counters.profit_by_player_count,
        "checkpoint_seats": counters.checkpoint_seats,
        "opponent_seats": counters.opponent_seats,
        "reload_check_passed": True,
        "versions": {
            name: version(name)
            for name in ("pokerkit", "gymnasium", "stable-baselines3", "sb3-contrib", "torch", "numpy")
        },
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved experiment to {output.resolve()}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-play", action="store_true")
    parser.add_argument("--checkpoint-interval", type=int, default=10_000)
    parser.add_argument("--checkpoint-probability", type=float, default=0.5)
    parser.add_argument("--max-checkpoints", type=int, default=8)
    parser.add_argument("--players", type=int, nargs="+", choices=range(2, 10), default=[2])
    parser.add_argument("--session-hands", type=int, default=90)
    args = parser.parse_args()
    train(args.decisions, args.seed, args.output,
          self_play=args.self_play, checkpoint_interval=args.checkpoint_interval,
          checkpoint_probability=args.checkpoint_probability,
          max_checkpoints=args.max_checkpoints,
          player_counts=args.players, session_hands=args.session_hands)


if __name__ == "__main__":
    main()
