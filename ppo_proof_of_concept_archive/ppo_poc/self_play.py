"""Frozen checkpoint opponents and a small per-hand self-play population."""

from pathlib import Path
import random

import numpy as np
from sb3_contrib import MaskablePPO
import torch

from .opponents import OPPONENT_NAMES, make_opponent


class CheckpointOpponent:
    """Play a saved policy with masks and the environment's opponent RNG.

    Loading SB3 models normally resets global random generators. Preserve those
    states so adding an opponent does not reset the learner's random stream.
    Opponent sampling itself uses NumPy's supplied Generator, not Torch's RNG.
    """

    def __init__(self, path):
        self.checkpoint = str(Path(path).resolve())
        self.name = f"checkpoint:{Path(path).stem}"
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                model = MaskablePPO.load(self.checkpoint, device="cpu")
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        self.policy = model.policy
        self.policy.set_training_mode(False)
        self.policy.requires_grad_(False)

    def choose_action(self, observation, mask, rng):
        if not np.any(mask):
            raise ValueError("A checkpoint opponent needs a legal action.")
        with torch.no_grad():
            tensor, _ = self.policy.obs_to_tensor(observation)
            distribution = self.policy.get_distribution(tensor, action_masks=mask)
            probabilities = distribution.distribution.probs.cpu().numpy()[0].astype(float)
        # Enforce exact zeroes and normalize after float32 -> float64 conversion.
        probabilities[~np.asarray(mask, dtype=bool)] = 0
        probabilities /= probabilities.sum()
        return int(rng.choice(len(mask), p=probabilities))


class CheckpointPool:
    """Sample one scripted or frozen historical policy per opponent seat/hand.

    Before the first snapshot, all opponents are scripted. Thereafter the
    checkpoint branch has `checkpoint_probability`; each branch is uniform.
    Old files stay on disk even when evicted from the bounded active pool.
    The environment keeps its sampled object until that hand has completed.
    """

    def __init__(self, scripted_names=OPPONENT_NAMES, checkpoint_probability=0.5,
                 max_checkpoints=8):
        if not 0 <= checkpoint_probability <= 1:
            raise ValueError("checkpoint_probability must be between zero and one.")
        if not isinstance(max_checkpoints, int) or max_checkpoints < 1:
            raise ValueError("max_checkpoints must be a positive integer.")
        self.scripted = tuple(make_opponent(name) for name in scripted_names)
        if not self.scripted:
            raise ValueError("A checkpoint pool needs scripted warmup opponents.")
        self.checkpoint_probability = checkpoint_probability
        self.max_checkpoints = max_checkpoints
        self.checkpoints = []
        self.manifest = []

    def add_checkpoint(self, path, learner_decisions):
        opponent = CheckpointOpponent(path)
        if any(row["path"] == opponent.checkpoint for row in self.manifest):
            raise ValueError("This checkpoint is already in the population.")
        self.checkpoints.append(opponent)
        if len(self.checkpoints) > self.max_checkpoints:
            self.checkpoints.pop(0)
        self.manifest.append({
            "path": opponent.checkpoint,
            "learner_decisions": learner_decisions,
        })

    def sample(self, rng):
        if self.checkpoints and rng.random() < self.checkpoint_probability:
            return self.checkpoints[int(rng.integers(len(self.checkpoints)))]
        return self.scripted[int(rng.integers(len(self.scripted)))]
