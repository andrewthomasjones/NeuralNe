"""Tests for the toy summary-statistic posterior used to exercise the pipeline."""

import numpy as np
import torch

from neuralne.design import SamplingDesign
from neuralne.simulate import simulate_dataset
from neuralne.train import collate, encode
from neuralne.train.toy import ToyPosterior, drift_summaries

ONE = SamplingDesign.one_sample(50, 300)
TWO = SamplingDesign.temporal((30, 30), 100, (5,))


def batch_for(design, ne, seed=0):
    """Encode one dataset simulated with nominal Ne `ne` as a batch of one."""
    dataset = simulate_dataset(design, ne, np.random.default_rng(seed))
    return collate([encode(dataset, design)])


def test_ld_summary_is_larger_for_small_ne():
    """Excess r^2 (drift LD) is larger for small Ne; one-sample has no temporal term."""
    small = drift_summaries(batch_for(ONE, 20)["genotypes"])
    large = drift_summaries(batch_for(ONE, 1000)["genotypes"])
    assert small.shape == (1, 3)
    assert small[0, 0] > large[0, 0]
    assert small[0, 2] == 0  # no temporal term for a one-sample design


def test_temporal_shift_summary_is_larger_for_small_ne():
    """Allele-frequency change between samples is larger for small Ne."""
    small = drift_summaries(batch_for(TWO, 15)["genotypes"])
    large = drift_summaries(batch_for(TWO, 1500)["genotypes"])
    assert small.shape == (1, 5)
    assert small[0, 4] > large[0, 4]


def test_summaries_ignore_missing_and_padding():
    """Fully missing individuals leave the summaries finite."""
    genotypes = batch_for(ONE, 100)["genotypes"].clone()
    genotypes[:, :, -5:] = -1  # five individuals entirely missing
    assert torch.isfinite(drift_summaries(genotypes)).all()


def test_loss_is_finite_and_differentiable():
    """The Gaussian NLL is finite and gives every parameter a gradient."""
    model = ToyPosterior(n_samples=2)
    batch = batch_for(TWO, 100)
    loss = model.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())
