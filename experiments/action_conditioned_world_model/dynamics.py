"""Train on actual visual histories. Imagine from predicted latents at test time."""

import torch
from torch import nn
from vision import weighted_error


class Dynamics(nn.Module):
    """Predict the moving part of a 64-D visual latent while preserving appearance."""

    def __init__(self, vision, conditioned=True):
        super().__init__()
        # Freeze for identical representations across both arms. Decoder gradients
        # can still reach predicted centers through the sampling grid.
        self.vision = vision.requires_grad_(False)
        self.conditioned = conditioned
        self.embedding = nn.Embedding(5, 8)
        self.gru = nn.GRU(12, 32, batch_first=True)
        self.motion = nn.Linear(32, 2)

    def forward(self, current, previous, actions, hidden=None):
        """Map float [B,T,64] and long [B,T] to next latents and [1,B,32] memory."""
        position = current[..., :2]
        # Displacements expose velocity evidence without reading true velocities.
        difference = position - previous[..., :2]
        if not self.conditioned:
            actions = torch.zeros_like(actions)
        inputs = torch.cat([position / 31, difference, self.embedding(actions)], -1)
        # None initializes zeros for each new episode. The GRU only reads the past.
        features, hidden = self.gru(inputs, hidden)
        next_position = (position + self.motion(features)).clamp(2, 29)
        return torch.cat([next_position, current[..., 2:]], -1), hidden

    def rollout(self, prefix, actions):
        """Given K real frames and T actions, return [B,T-K+1,3,32,32] futures."""
        batch, known = prefix.shape[:2]
        latent = self.vision.encode(prefix.flatten(0, 1)).reshape(batch, known, 64)
        previous = torch.cat([latent[:, :1], latent[:, :-1]], 1)
        # a[K-1] produces the first unknown observation. Keep the final GRU memory.
        predicted, hidden = self(latent, previous, actions[:, :known])
        current = predicted[:, -1:]
        previous = latent[:, -1:]
        future = [current]
        for t in range(known, actions.size(1)):
            following, hidden = self(current, previous, actions[:, t : t + 1], hidden)
            previous, current = current, following
            future.append(current)
        codes = torch.cat(future, 1)
        return self.vision.decode(codes.flatten(0, 1)).reshape(batch, -1, 3, 32, 32)


def prediction_loss(model, frames, actions):
    """Teacher-force all steps. Match next visual centers and decoded RGB."""
    batch, length = frames.shape[:2]
    latent = model.vision.encode(frames.flatten(0, 1)).reshape(batch, length, 64)
    current = latent[:, :-1]
    previous = torch.cat([current[:, :1], current[:, :-1]], 1)
    predicted, _ = model(current, previous, actions)
    center_loss = (predicted[..., :2] - latent[:, 1:, :2]).square().mean()
    decoded = model.vision.decode(predicted.flatten(0, 1))
    return center_loss + 10 * weighted_error(decoded, frames[:, 1:].flatten(0, 1))
