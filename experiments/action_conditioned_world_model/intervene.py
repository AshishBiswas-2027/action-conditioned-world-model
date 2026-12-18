"""Compare paired left/right interventions with identical visual evidence."""

import torch
from data import step, render
from evaluate import save_rows, strip
from vision import center


@torch.no_grad()
def compare(models, data, folder, device):
    """Branch 200 test episodes at frame four. Score wall events separately."""
    images, actions, states = data
    prefix = (
        torch.from_numpy(images[1800:, :5]).permute(0, 1, 4, 2, 3).to(device).float()
        / 255
    )
    branches = []
    rows = []
    for direction in [3, 4]:
        commands = actions[1800:].copy()
        commands[:, 4:] = direction
        state = states[1800:, 4]
        truth = []
        for t in range(4, 20):
            # Only the reference simulator sees continuous state.
            state = step(state, commands[:, t])
            image = torch.from_numpy(render(state)).to(device)
            truth.append(image.permute(0, 3, 1, 2).float() / 255)
        outputs = {"truth": torch.stack(truth, 1)}
        for name, model in models.items():
            outputs[name] = model.rollout(prefix, torch.from_numpy(commands).to(device))
        branches.append(outputs)
    animation = []
    for t in range(16):
        examples = []
        for name in branches[0]:
            left = branches[0][name][:, t]
            right = branches[1][name][:, t]
            examples.append(torch.stack([left[0], right[0]]))
            displacement = center(right) - center(left)
            truth_left = center(branches[0]["truth"][:, t])
            truth_right = center(branches[1]["truth"][:, t])
            # A rendered disk flush with a side wall has centroid x=2 or 29
            # up to rasterization. This measures proximity, not collision time.
            wall = (truth_left[:, 0] < 2.5) | (truth_right[:, 0] > 28.5)
            error = (center(left) - truth_left).norm(dim=1)
            error += (center(right) - truth_right).norm(dim=1)
            error = error / 2
            rows.append(
                dict(
                    model=name,
                    horizon=t + 1,
                    separation=displacement.norm(dim=1).mean().item(),
                    pixels=error.mean().item(),
                    near_wall=int(wall.sum()),
                    wall_error=error[wall].mean().item() if wall.any() else "",
                    interior_error=error[~wall].mean().item() if (~wall).any() else "",
                )
            )
        animation.append(strip(examples).resize((256, 384), resample=0))
    animation[4].save(folder / "branches.png")
    animation[0].save(
        folder / "branches.gif",
        save_all=True,
        append_images=animation[1:],
        duration=240,
        loop=0,
    )
    save_rows(folder / "branches.csv", rows)
