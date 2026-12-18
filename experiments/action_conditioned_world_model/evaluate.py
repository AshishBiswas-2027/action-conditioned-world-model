"""Held-out metrics. All distances are between rendered image centroids."""

import csv

import torch
from torch.nn import functional as F
from PIL import Image
import matplotlib.pyplot as plt
from vision import center


def metrics(predicted, target):
    """Score float [B,3,H,W] in [0,1]. Pool over examples before computing PSNR."""
    error = predicted - target
    mse = error.square().mean()
    distances = (center(predicted) - center(target)).norm(dim=1)

    # Uniform 7x7 valid windows, population covariance, range one.
    def local(image):
        return F.avg_pool2d(image, 7, stride=1)

    x, y = local(predicted), local(target)
    covariance = local(predicted * target) - x * y
    variance_sum = local(predicted.square() + target.square()) - x * x - y * y
    brightness = (2 * x * y + 0.0001) / (x * x + y * y + 0.0001)
    structure = (2 * covariance + 0.0009) / (variance_sum + 0.0009)
    return dict(
        mse=mse.item(),
        mae=error.abs().mean().item(),
        psnr=(-10 * mse.log10()).item(),
        ssim=(brightness * structure).mean().item(),
        pixels=distances.mean().item(),
        fg=error[target > 0.5].square().mean().item(),
    )


def save_rows(path, rows):
    """Write one dictionary per observation with explicit column names."""
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def strip(rows):
    """Convert list of float [time,3,H,W] sequences to a PIL contact sheet."""
    lines = []
    for frames in rows:
        lines.append(torch.cat(list(frames), dim=2))
    pixels = torch.cat(lines, dim=1).permute(1, 2, 0)
    return Image.fromarray((pixels.cpu().numpy() * 255).round().astype("uint8"))


@torch.no_grad()
def evaluate(vision, models, data, folder, device):
    """Score only the final 200 episodes after validation checkpoint selection."""

    folder.mkdir(exist_ok=True, parents=True)
    frames = (
        torch.from_numpy(data[0][1800:]).permute(0, 1, 4, 2, 3).to(device).float() / 255
    )
    actions = torch.from_numpy(data[1][1800:]).to(device)
    target = frames[:, 5:]
    reference = frames[:, 4]
    reconstructed = vision(reference)
    save_rows(
        folder / "reconstruction.csv",
        [
            dict(model="black", **metrics(torch.zeros_like(reference), reference)),
            dict(model="vision", **metrics(reconstructed, reference)),
        ],
    )
    strip([reference[:8], reconstructed[:8]]).save(folder / "reconstruction.png")
    # expand repeats a single observation without copying memory.
    predictions = {"persist": reference[:, None].expand_as(target)}
    for name, model in models.items():
        predictions[name] = model.rollout(frames[:, :5], actions)

    rows = []
    examples = [target[0]]
    for name, prediction in predictions.items():
        distances = []
        examples.append(prediction[0])
        for t in range(16):
            scores = metrics(prediction[:, t], target[:, t])
            distances.append(scores["pixels"])
            rows.append(dict(model=name, horizon=t + 1, **scores))
        plt.plot(range(1, 17), distances, label=name)
    plt.xlabel("Steps beyond prefix")
    plt.ylabel("Mean center error (pixels)")
    plt.legend()
    plt.savefig(folder / "error.png")
    plt.close()
    strip(examples).save(folder / "trajectory.png")
    save_rows(folder / "scores.csv", rows)


@torch.no_grad()
def compare_weights(plain, weighted, data, folder, device):
    """Compare two reconstruction objectives on the same held-out frame index."""
    images = (
        torch.from_numpy(data[0][1800:, 4]).permute(0, 3, 1, 2).to(device).float() / 255
    )
    rows = []
    for name, model in [("plain", plain), ("weighted", weighted)]:
        rows.append(dict(model=name, **metrics(model(images), images)))
    save_rows(folder / "weighting.csv", rows)
