"""Shared epoch runner. Validation alone chooses weights for downstream use."""

import time
import torch
from torch.utils.data import DataLoader
from data import dataset, SPLITS
from vision import weighted_error


def reconstruction(model, frames, actions):
    """Merge batch and time for independent image fitting. Actions are unused."""
    images = frames.flatten(0, 1)
    return weighted_error(model(images), images)


def fit(name, model, objective, data, folder, epochs, device, seed=42, batch=32):
    """Fit on uint8 episodes, resume last epoch and return best validation model."""
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / (name + ".pt")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    start = 0
    best = float("inf")
    history = []
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        best = saved["best"]
        history = saved["history"]
        start = len(history)

    for epoch in range(start, epochs):
        # Epoch-specific seeds reproduce shuffle order after an interrupted run.
        torch.manual_seed(seed + epoch)
        clock = time.monotonic()
        losses = []
        for split in SPLITS[:2]:
            training = split == SPLITS[0]
            model.train(training)
            episodes = dataset(data[0], data[1], split)
            loader = DataLoader(episodes, batch_size=batch, shuffle=training)
            total = 0
            for frames, actions in loader:
                frames = frames.to(device).float() / 255
                with torch.set_grad_enabled(training):
                    loss = objective(model, frames, actions.to(device))
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite loss")
                    if training:
                        # Gradients accumulate unless cleared. Backward applies the
                        # chain rule, then Adam changes weights using those gradients.
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                total += loss.item() * len(frames)
            losses.append(total / len(episodes))
        history.append(losses)
        print(name, epoch + 1, *losses, round(time.monotonic() - clock, 2), flush=True)
        if losses[1] < best:
            best = losses[1]
            torch.save(model.state_dict(), folder / (name + "_best.pt"))
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                best=best,
                history=history,
            ),
            last,
        )
    model.load_state_dict(
        torch.load(folder / (name + "_best.pt"), map_location=device, weights_only=True)
    )
    return model.eval()


def plain_reconstruction(model, frames, actions):
    """Ablate foreground weighting using the same image order and architecture."""
    images = frames.flatten(0, 1)
    return (model(images) - images).square().mean()
