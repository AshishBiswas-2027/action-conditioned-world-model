import torch
from evaluate import metrics


def test_known_translation():
    image = torch.zeros(1, 3, 32, 32)
    image[:, :, 10, 10] = 1
    same = metrics(image, image)
    assert same["mse"] == 0 and same["ssim"] == 1
    moved = metrics(image.roll(3, 3), image)
    assert moved["pixels"] == 3 and moved["fg"] == 1
    assert moved["mse"] == 2 / 1024
