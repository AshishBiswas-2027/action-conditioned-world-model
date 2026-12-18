import torch
from dynamics import Dynamics, prediction_loss
from vision import Vision


def test_learning_and_mask():
    frames = torch.zeros(3, 6, 3, 32, 32)
    frames[:, :, :, 10:13, 10:13] = 1
    actions = torch.ones(3, 5, dtype=torch.long)
    model = Dynamics(Vision())
    optimizer = torch.optim.Adam(model.parameters())
    before = model.motion.weight.detach().clone()
    loss = prediction_loss(model, frames, actions)
    assert loss.isfinite()
    loss.backward()
    assert model.embedding.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, model.motion.weight)
    model.conditioned = False
    result = model.rollout(frames[:, :2], actions)
    assert result.shape == (3, 4, 3, 32, 32)
    assert torch.equal(result, model.rollout(frames[:, :2], actions + 1))


def test_future_commands_cannot_change_the_past():
    """Changing only the last impulse must preserve every earlier prediction."""
    torch.manual_seed(42)
    model = Dynamics(Vision())
    prefix = torch.rand(2, 5, 3, 32, 32)
    actions = torch.zeros(2, 8, dtype=torch.long)
    first = model.rollout(prefix, actions)
    actions[:, -1] = 4
    second = model.rollout(prefix, actions)
    assert torch.equal(first[:, :-1], second[:, :-1])
    assert not torch.equal(first[:, -1], second[:, -1])
