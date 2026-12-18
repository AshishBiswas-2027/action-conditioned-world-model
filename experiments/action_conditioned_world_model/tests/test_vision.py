import torch
from vision import Vision, center, weighted_error


def test_autoencoder():
    images = torch.zeros(2, 3, 32, 32)
    images[:, :, 9, 6] = 1
    model = Vision()
    assert center(images)[0].tolist() == [6, 9]
    assert model.encode(images).shape == (2, 64)
    output = model(images)
    assert output.shape == images.shape
    weighted_error(output, images).backward()
    assert model.appearance[0].weight.grad.abs().sum() > 0
