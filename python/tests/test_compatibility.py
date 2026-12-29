"""A reminder to raise `COMPATIBILITY` when what a trained model depends on changes."""

import pytest
import torch

import neuralne
from neuralne.design import SamplingDesign
from neuralne.nets import NeNetwork, preset
from neuralne.simulate import LogUniformPrior, SimulatorConfig
from neuralne.train.data import SimulationStream

ONE = SamplingDesign((12,), 40)
TWO = SamplingDesign((10, 12), 40, (2,))
# The compatibility number these belong to, and for each design and sampling plan the sum of the
# simulated genotypes, the sum of log10 of the realized Ne, and the output of a network.
PINNED_FOR = 1
PINNED = {
    (ONE, "I"): (1044, 8.91984, -11.55026),
    (TWO, "I"): (1604, 8.78311, -10.44600),
    (TWO, "II"): (1643, 8.79255, -10.68641),
}


def outcome(design, plan):
    """The simulations and the network in three numbers."""
    simulator = SimulatorConfig(maf=0.05, missing_rate=0.05, sampling_plan=plan)
    stream = SimulationStream(design, 7, 4, LogUniformPrior(10, 500), simulator, n_batches=1)
    batch = stream.make_batch(0)
    network = NeNetwork(preset("default"), design).eval()
    with torch.no_grad():
        for k, weights in enumerate(network.parameters()):  # the same on every system
            weights.copy_(torch.sin(torch.arange(weights.numel()) + k + 1.0).view_as(weights) / 4)
        mixture = network(batch)
        output = mixture.log_prob(batch["target"]).sum().item()
    return int(batch["genotypes"].sum()), batch["target"].sum().item(), output


@pytest.mark.parametrize(("design", "plan"), PINNED)
def test_nothing_a_model_depends_on_changed_without_a_new_number(design, plan):
    """If the values differ, models and simulations already in users' caches no longer suit.

    Raise `COMPATIBILITY` in `neuralne/__init__.py`, then put the new number and values here. Not
    noticed: changes that only linked loci or microsatellites see, and changes to how networks are
    trained or to what is saved with a model or a checkpoint. A new NumPy could change the random
    numbers: then the values change, but the number need not.
    """
    assert neuralne.COMPATIBILITY == PINNED_FOR
    genotypes, target, output = PINNED[design, plan]
    now = outcome(design, plan)
    assert now[0] == genotypes
    assert now[1:] == pytest.approx((target, output), rel=1e-4)
