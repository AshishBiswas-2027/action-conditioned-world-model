"""Small Gaussian extensions. Spatial coordinates remain visible inductive biases."""

import torch
from torch import nn
from vision import Vision, weighted_error


def gaussian(parameters, sample):
    """Split float [B,2D] into mean and log variance. Return draw, mean, log variance."""
    mean, logvar = parameters.chunk(2, dim=-1)
    # Bound variance to avoid numerical overflow. Gradients pass through scale.
    logvar = logvar.clamp(-8, 5)
    value = mean
    if sample:
        value = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
    return value, mean, logvar


def kl(mean, logvar, prior_mean=0.0, prior_logvar=0.0):
    """Diagonal Gaussian KL(q||p), summed over features, averaged over examples."""
    variance_ratio = (logvar - prior_logvar).exp()
    distance = (mean - prior_mean).square() / torch.as_tensor(
        prior_logvar, device=mean.device
    ).exp()
    return 0.5 * (prior_logvar - logvar + variance_ratio + distance - 1).sum(-1).mean()


class PatchVAE(nn.Module):
    """Conditional VAE of appearance given a measured image center."""

    def __init__(self):
        super().__init__()
        self.vision = Vision()
        self.posterior = nn.Linear(62, 124)

    def forward(self, images):
        """Map [B,3,32,32] to RGB and posterior statistics [B,62]."""
        code = self.vision.encode(images)
        sample, mean, logvar = gaussian(self.posterior(code[:, 2:]), self.training)
        return self.vision.decode(torch.cat([code[:, :2], sample], 1)), mean, logvar


def vae_loss(model, frames, actions):
    """Negative ELBO up to constants with unit-variance Gaussian pixel likelihood."""
    images = frames.flatten(0, 1)
    decoded, mean, logvar = model(images)
    nll = 0.5 * (decoded - images).square().flatten(1).sum(1).mean()
    return nll + kl(mean, logvar)


class RSSM(nn.Module):
    """Recurrent 32-D memory and Gaussian 2-D displacement. Appearance stays fixed."""

    def __init__(self, vision):
        super().__init__()
        self.vision = vision.requires_grad_(False)
        self.embedding = nn.Embedding(5, 8)
        self.cell = nn.GRUCell(12, 32)
        self.prior = nn.Linear(32, 4)
        self.posterior = nn.Linear(34, 4)

    def forward(self, prefix, actions, sample=False):
        """Predict all T images [B,T,3,32,32] and mean KL for observed transitions."""
        batch, known = prefix.shape[:2]
        codes = self.vision.encode(prefix.flatten(0, 1)).reshape(batch, known, 64)
        appearance = codes[:, 0, 2:]
        position = codes[:, 0, :2]
        motion = torch.zeros_like(position)
        hidden = prefix.new_zeros(batch, 32)
        predictions = []
        penalty = prefix.new_zeros(())
        for t in range(actions.size(1)):
            # Recurrent state summarizes past stochastic motions and current action.
            inputs = torch.cat(
                [position / 31, motion, self.embedding(actions[:, t])], 1
            )
            hidden = self.cell(inputs, hidden)
            motion, mu, logvar = gaussian(self.prior(hidden), sample)
            if t + 1 < known:
                evidence = codes[:, t + 1, :2] - position
                features = torch.cat([hidden, evidence], 1)
                motion, q, qlog = gaussian(self.posterior(features), sample)
                penalty = penalty + kl(q, qlog, mu, logvar)
            predicted = (position + motion).clamp(2, 29)
            predictions.append(torch.cat([predicted, appearance], 1))
            # Correct with pixels only inside the prefix. Later use the prior.
            position = codes[:, t + 1, :2] if t + 1 < known else predicted
        latent = torch.stack(predictions, 1)
        frames = self.vision.decode(latent.flatten(0, 1))
        return frames.reshape(batch, -1, 3, 32, 32), penalty / max(1, known - 1)

    def rollout(self, prefix, actions, sample=False):
        """Return futures only. Set sample=True to draw a stochastic trajectory."""
        images, _ = self(prefix, actions, sample)
        return images[:, prefix.size(1) - 1 :]


def rssm_loss(model, frames, actions):
    """Posterior reconstruction plus KL regularization. Validation uses means."""
    decoded, penalty = model(frames, actions, sample=model.training)
    return 100 * weighted_error(decoded, frames[:, 1:]) + 0.05 * penalty


@torch.no_grad()
def diagnose(vae, rssm, data, folder, device):
    """Audit posterior collapse and prior-mean rollouts on held-out observations."""
    from evaluate import metrics, save_rows

    images = (
        torch.from_numpy(data[0][1800:]).permute(0, 1, 4, 2, 3).to(device).float() / 255
    )
    actions = torch.from_numpy(data[1][1800:]).to(device)
    decoded, mean, logvar = vae(images[:, 4])
    active = (mean.var(0) > 0.01).sum().item()
    save_rows(
        folder / "vae.csv",
        [
            dict(
                active=active,
                kl=kl(mean, logvar).item(),
                **metrics(decoded, images[:, 4])
            )
        ],
    )
    future = rssm.rollout(images[:, :5], actions)
    rows = []
    for t in range(16):
        rows.append(dict(horizon=t + 1, **metrics(future[:, t], images[:, t + 5])))
    save_rows(folder / "rssm.csv", rows)
