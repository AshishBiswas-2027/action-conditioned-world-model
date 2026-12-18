"""Seeded episodes. Only pixels and actions cross the training boundary."""

import numpy as np
import torch
from torch.utils.data import TensorDataset

# Image rows increase downwards. Each impulse has magnitude one.
ACCEL = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]], np.float32)
SPLITS = (slice(0, 1600), slice(1600, 1800), slice(1800, 2000))


def step(state, action):
    """Advance float32 [..., x/y/vx/vy] by integer IDs [...], without mutation."""
    velocity = 0.7 * state[..., 2:] + ACCEL[action]
    proposed = state[..., :2] + velocity
    # Keep the entire radius-two disk visible. Only the wall-normal speed resets.
    position = proposed.clip(2, 29)
    velocity = np.where(position == proposed, velocity, 0)
    return np.concatenate([position, velocity], axis=-1)


def render(state):
    """Rasterize [...,4] continuous states as uint8 [...,32,32,3] white disks."""
    y, x = np.ogrid[:32, :32]
    # Two singleton axes broadcast each center over its own 32 by 32 grid.
    dx = x - state[..., 0, None, None]
    dy = y - state[..., 1, None, None]
    mask = dx**2 + dy**2 <= 4
    return np.repeat(mask[..., None], 3, axis=-1).astype(np.uint8) * 255


def generate(seed=42, count=2000):
    """Return RGB frames, int64 impulses and evaluation states in episode order."""
    rng = np.random.default_rng(seed)
    actions = rng.integers(5, size=(count, 20))
    states = np.zeros((count, 21, 4), np.float32)
    states[:, 0, :2] = rng.uniform(2, 29, (count, 2))
    states[:, 0, 2:] = rng.uniform(-1, 1, (count, 2))
    images = np.empty((count, 21, 32, 32, 3), np.uint8)
    images[:, 0] = render(states[:, 0])
    for t in range(20):
        states[:, t + 1] = step(states[:, t], actions[:, t])
        images[:, t + 1] = render(states[:, t + 1])
    return images, actions, states


def dataset(images, actions, split):
    """Slice whole episodes first. Keep uint8 until batching to conserve RAM."""
    frames = torch.from_numpy(images[split]).permute(0, 1, 4, 2, 3)
    return TensorDataset(frames, torch.from_numpy(actions[split]))
