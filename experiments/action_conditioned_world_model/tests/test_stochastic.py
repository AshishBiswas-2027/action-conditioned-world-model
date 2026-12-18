from stochastic import PatchVAE, RSSM, kl, rssm_loss, vae_loss
from vision import Vision
import torch


def test_gaussian_models():
    zeros = torch.zeros(2, 2)
    assert kl(zeros, zeros) == 0
    assert kl(zeros + 1, zeros) == 1
    frames = torch.rand(2, 4, 3, 32, 32)
    actions = torch.ones(2, 3, dtype=torch.long)
    vae = PatchVAE()
    rssm = RSSM(Vision())
    for model, objective in [(vae, vae_loss), (rssm, rssm_loss)]:
        loss = objective(model, frames, actions)
        assert loss.isfinite()
        loss.backward()
        assert model.posterior.weight.grad.abs().sum() > 0
    assert rssm.prior.weight.grad.abs().sum() > 0
    assert rssm.rollout(frames[:, :2], actions, True).shape == (2, 2, 3, 32, 32)
