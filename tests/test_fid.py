import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment_runner import AnyClass
from src.utils.metrics import SimpleClassifier, compute_fid, frechet_distance


class Pictures(torch.nn.Module):
    """A "generator" that draws from the same distribution as the real pictures, plus a shift."""

    def __init__(self, shift=0.0):
        super().__init__()
        self.shift = shift

    def forward(self, z):
        return torch.randn(len(z), 1, 32, 32) * 0.5 + self.shift


@pytest.fixture
def setup():
    torch.manual_seed(0)
    draw = Pictures()
    loader = [(draw(torch.empty(500, 1)), None) for _ in range(8)]
    return SimpleClassifier().eval(), loader


def test_a_perfect_generator_is_at_the_floor(setup):
    classifier, loader = setup
    fid, floor = compute_fid(Pictures(), 100, "cpu", classifier, loader, n_samples=2000)
    shifted, _ = compute_fid(Pictures(0.3), 100, "cpu", classifier, loader, n_samples=2000)
    assert fid == pytest.approx(floor, rel=0.5)
    assert shifted > 20 * fid


def test_distance_of_two_known_gaussians():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, (200000, 2)), rng.normal([3, 0], [2, 1], (200000, 2))
    assert frechet_distance(a, b) == pytest.approx(3**2 + (2 - 1) ** 2, rel=0.02)


def test_too_few_pictures_are_refused():
    with pytest.raises(ValueError, match="too few"):
        frechet_distance(np.zeros((256, 2048)), np.zeros((256, 2048)))


def test_conditional_generators_are_scored_on_all_classes():
    drawn = AnyClass(lambda z, labels: labels, num_classes=10)(torch.zeros(500, 100))
    assert set(drawn.tolist()) == set(range(10))
