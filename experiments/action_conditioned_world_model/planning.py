"""Replan after each real observation using a learned visual transition."""

import numpy as np
import torch
from data import render, step
from evaluate import save_rows
from vision import center


@torch.no_grad()
def shoot(model, prefix, past, goals, candidates):
    """Rank [B,N,H] integer plans by terminal distance to [B,2] pixel goals."""
    count = candidates.size(1)
    # Each candidate needs the same real observation and action history.
    histories = prefix.repeat_interleave(count, dim=0)
    commands = torch.cat(
        [past.repeat_interleave(count, dim=0), candidates.flatten(0, 1)], dim=1
    )
    future = model.rollout(histories, commands)
    terminal = center(future[:, -1]).reshape(len(goals), count, 2)
    costs = (terminal - goals[:, None, :]).norm(dim=-1)
    best = costs.argmin(dim=1)
    return candidates[torch.arange(len(goals), device=goals.device), best, 0]


def plan(model, data, folder, device):
    """Compare 12 real steps from 32 matched test prefixes. Success within 2 px."""
    rng = np.random.default_rng(42)
    goals = rng.integers(3, 29, size=(32, 2))
    targets = torch.tensor(goals, device=device)
    episodes = slice(1800, 1832)
    rows = []
    for policy in ["random", "mpc"]:
        state = data[2][episodes, 4]
        prefix = (
            torch.from_numpy(data[0][episodes, :5])
            .permute(0, 1, 4, 2, 3)
            .to(device)
            .float()
            / 255
        )
        past = torch.from_numpy(data[1][episodes, :4]).to(device)
        for t in range(12):
            if policy == "random":
                action = torch.tensor(rng.integers(5, size=32), device=device)
            else:
                plans = torch.tensor(rng.integers(5, size=(32, 32, 4)), device=device)
                action = shoot(model, prefix, past, targets, plans)
            # State belongs to the environment. The policy gets rendered feedback only.
            state = step(state, action.cpu().numpy())
            frame = (
                torch.from_numpy(render(state)).permute(0, 3, 1, 2).to(device).float()
                / 255
            )
            prefix = torch.cat([prefix[:, 1:], frame[:, None]], dim=1)
            past = torch.cat([past[:, 1:], action[:, None]], dim=1)
        distances = np.linalg.norm(state[:, :2] - goals, axis=1)
        for i, distance in enumerate(distances):
            rows.append(
                dict(
                    policy=policy,
                    episode=1800 + i,
                    goal_x=goals[i, 0],
                    goal_y=goals[i, 1],
                    pixels=distance,
                    success=int(distance <= 2),
                )
            )
    save_rows(folder / "planning.csv", rows)
