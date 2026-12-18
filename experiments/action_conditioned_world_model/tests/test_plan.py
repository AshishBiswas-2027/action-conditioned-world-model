import torch
from planning import shoot


def test_choose_closer_goal():
    class Toy:
        def rollout(self, prefix, commands):
            # Two alternatives end at x=3 and x=8 respectively.
            images = torch.zeros(2, 1, 3, 32, 32)
            images[0, :, :, 5, 3] = 1
            images[1, :, :, 5, 8] = 1
            return images

    candidates = torch.tensor([[[3], [4]]])
    chosen = shoot(
        Toy(),
        torch.zeros(1, 1, 3, 32, 32),
        torch.empty(1, 0, dtype=torch.long),
        torch.tensor([[8, 5]]),
        candidates,
    )
    assert chosen.item() == 4
