"""Object-centric autoencoder for a single bright object on a dark canvas."""

import torch
from torch import nn
from torch.nn import functional as F


def center(images):
    """Compute brightness-weighted (x,y) in pixels from float [B,3,32,32]."""
    brightness = images.mean(1)
    axis = torch.arange(32, device=images.device)
    mass = brightness.sum((1, 2))
    # Summing rows leaves column weights for x. Reverse the roles for y.
    x = (brightness.sum(1) * axis).sum(1)
    y = (brightness.sum(2) * axis).sum(1)
    # An empty frame has undefined center. Use the canvas midpoint explicitly.
    mass = mass.unsqueeze(1)
    coordinates = torch.stack([x, y], 1) / mass.clamp_min(1e-6)
    return torch.where(mass > 0, coordinates, 15.5)


class Vision(nn.Module):
    """Encode RGB as two visual moments plus 62 learned appearance features."""

    def __init__(self):
        super().__init__()
        # Each stride halves width and height. Flatten keeps B separate.
        self.appearance = nn.Sequential(
            nn.Conv2d(3, 8, 4, 2, 1),
            nn.ReLU(),  # [B,8,16,16]
            nn.Conv2d(8, 8, 4, 2, 1),
            nn.ReLU(),  # [B,8,8,8]
            nn.Flatten(),
            nn.Linear(512, 62),
            nn.Tanh(),
        )
        # Decode a local patch so the same weights work anywhere on screen.
        self.patch = nn.Sequential(
            nn.Linear(62, 32),
            nn.Unflatten(1, (8, 2, 2)),
            nn.ConvTranspose2d(8, 8, 4, 2, 1),
            nn.ReLU(),  # [B,8,4,4]
            nn.ConvTranspose2d(8, 3, 4, 2, 1),
            nn.Sigmoid(),
        )  # [B,3,8,8]

    def encode(self, images):
        """Join pixel-derived center and CNN features along the feature axis [B,64]."""
        return torch.cat([center(images), self.appearance(images)], dim=1)

    def decode(self, latent):
        """Place [B,3,8,8] RGB patches at continuous centers, returning [B,3,32,32]."""
        patch = self.patch(latent[:, 2:])
        axis = torch.arange(32, device=latent.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        pixels = torch.stack([x, y], -1)
        # grid_sample asks where each output pixel lies in the source patch.
        # With align_corners=False the patch half-width is 4. Outside is black.
        grid = (pixels - latent[:, None, None, :2]) / 4
        return F.grid_sample(patch, grid, align_corners=False)

    def forward(self, images):
        """Reconstruct normalized float RGB batches without simulator inputs."""
        return self.decode(self.encode(images))


def weighted_error(prediction, target):
    """Mean RGB square error with 5x weight on true foreground pixels."""
    return ((prediction - target).square() * (1 + 4 * target)).mean()
