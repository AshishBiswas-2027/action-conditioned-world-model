from train import fit, reconstruction
from data import generate
from vision import Vision
import torch


def test_restore(tmp_path):
    data = generate()
    # Exercise the production split boundaries with one frame per episode.
    small = (data[0][:, :1], data[1][:, :0])
    first = fit("tiny", Vision(), reconstruction, small, tmp_path, 1, "cpu")
    loaded = fit("tiny", Vision(), reconstruction, small, tmp_path, 1, "cpu")
    for old, new in zip(first.parameters(), loaded.parameters()):
        assert torch.equal(old, new)
