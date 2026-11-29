"""Candidate-conditioned network with an untruncated recurrent hand encoder."""
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from .game import STATIC_WIDTH, CANDIDATE_WIDTH
from .history import HISTORY_WIDTH


def batch(observations):
    lengths = torch.tensor([len(o.history) for o in observations], dtype=torch.long)
    history = torch.zeros(len(observations), int(lengths.max()), HISTORY_WIDTH)
    for i, o in enumerate(observations):
        history[i, :len(o.history)] = torch.from_numpy(np.asarray(o.history, dtype=np.float32))
    return (torch.tensor(np.stack([o.static for o in observations]).astype(np.float32)), history, lengths,
            torch.tensor(np.stack([o.candidates for o in observations]).astype(np.float32)),
            torch.tensor(np.stack([o.mask for o in observations])))


class Network(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.history = nn.GRU(HISTORY_WIDTH, hidden, batch_first=True)
        self.context = nn.Sequential(nn.Linear(STATIC_WIDTH + hidden, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden + CANDIDATE_WIDTH, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, inputs):
        static, history, lengths, candidates, mask = inputs
        packed = pack_padded_sequence(history, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, last = self.history(packed)
        context = self.context(torch.cat([static, last[0]], -1))
        context = context[:, None, :].expand(-1, candidates.shape[1], -1)
        return self.head(torch.cat([context, candidates], -1)).squeeze(-1)

    @torch.no_grad()
    def values(self, observation):
        self.eval()
        values = self(batch([observation]))[0].cpu().numpy().astype(np.float64)
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite network output')
        return values


def regret_match(values, mask):
    positive = np.where(mask, np.maximum(values, 0), 0).astype(np.float64)
    if positive.sum() == 0:
        positive = mask.astype(np.float64)
    if positive.sum() == 0 or not np.isfinite(positive).all():
        raise ValueError('Invalid regret-matching input')
    return positive / positive.sum()


def policy_probabilities(network, observation):
    logits = network.values(observation)
    logits[~observation.mask] = -np.inf
    probabilities = np.exp(logits - logits.max())
    return probabilities / probabilities.sum()
