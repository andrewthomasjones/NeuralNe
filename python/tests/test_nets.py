"""Tests for the posterior networks: configs, mixture head, block pairs, network behaviour."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from neuralne.design import SamplingDesign
from neuralne.nets import BRANCHES, PRESETS, Mixture, NeNetwork, NetConfig, preset
from neuralne.nets.model import BlockPairs, DriftBranch, LDBranch, Standardised
from neuralne.train import SimulationStream

ONE = SamplingDesign.one_sample(20, 40)


@pytest.fixture(scope="module")
def batch():
    """A small simulated batch of eight one-sample datasets."""
    return SimulationStream(ONE, seed=0, batch_size=8).make_batch(0)


def test_config_round_trips_through_a_dict():
    """to_dict / from_dict give back an equal (hashable) config."""
    config = preset("small-no-kinship")
    assert NetConfig.from_dict(config.to_dict()) == config
    assert hash(config)


@pytest.mark.parametrize(
    "kwargs",
    [{"branches": ()}, {"branches": ("ld", "bogus")}, {"trunk_width": 0}, {"ld_channels": -1}],
)
def test_config_validation(kwargs):
    """Empty or unknown branches and non-positive sizes are refused."""
    with pytest.raises(ValueError):
        NetConfig(**kwargs)


def test_temporal_branch_presets_and_validation():
    """`-no-drift` / `-no-cross` drop a temporal branch; unknown temporal branches are refused."""
    assert preset("default-no-drift").temporal == ("cross",)
    assert preset("default-no-cross").temporal == ("drift",)
    assert NetConfig.from_dict(preset("default-no-drift").to_dict()) == preset("default-no-drift")
    with pytest.raises(ValueError):
        NetConfig(temporal=("drift", "bogus"))


def test_presets_and_ablation_names():
    """'-no-<branch>' drops branches from a preset and names the config after the request."""
    assert set(PRESETS) == {"default", "default-knownchr", "default-map", "default-branchnorm",
                            "default-centred", "small", "large"}  # fmt: skip
    assert preset("default-knownchr-no-ld").known_chromosomes
    config = preset("default-no-ld-no-scalars")
    assert config.branches == ("locus", "kinship")
    assert config.name == "default-no-ld-no-scalars"
    with pytest.raises(KeyError, match="unknown preset"):
        preset("huge")
    with pytest.raises(KeyError, match="cannot drop"):
        preset("default-no-ld-no-ld")


def test_mixture_density_integrates_to_one_and_cdf_matches():
    """The mixture density integrates to 1 and its CDF is the integral of the density."""
    raw = torch.tensor([[0.3, -0.2, 1.5, 2.5, -1.0, -0.5]])
    mixture = Mixture.from_raw(raw, components=2)
    grid = torch.linspace(-3, 8, 20001)
    density = mixture.log_prob(
        grid.unsqueeze(-1).expand(-1, 1)[:, 0].unsqueeze(0).T.squeeze(-1)
    ).exp()
    step = float(grid[1] - grid[0])
    assert float(density.sum()) * step == pytest.approx(1, abs=1e-3)
    y = torch.tensor([2.0])
    integral = float(density[grid <= 2.0].sum()) * step
    assert float(mixture.cdf(y)) == pytest.approx(integral, abs=1e-3)


def test_mixture_quantiles_invert_the_cdf_and_mean():
    """Quantiles are where the CDF reaches the requested probabilities."""
    raw = torch.tensor([[0.0, 1.0, 1.0, 3.0, -1.0, 0.0], [2.0, 0.0, 2.0, 2.5, -2.0, -2.0]])
    mixture = Mixture.from_raw(raw, components=2)
    probs = torch.tensor([0.005, 0.05, 0.5, 0.95, 0.995])
    q = mixture.quantiles(probs)
    assert q.shape == (2, 5)
    torch.testing.assert_close(mixture.cdf(q), probs.expand(2, -1), atol=1e-5, rtol=0)
    weights = torch.softmax(raw[:, :2], -1)
    torch.testing.assert_close(mixture.mean(), (weights * raw[:, 2:4]).sum(-1))


def test_block_pairs_match_brute_force_products():
    """Block products equal explicit sums over individuals for the reported locus pairs."""
    pairs = BlockPairs(n_loci=30, block_size=6, target_pairs=40, seed=1)
    assert pairs.n_blocks == 3
    assert pairs.n_pairs == 45
    values = torch.randn(2, 5, 30, 3)
    out = pairs(values)
    loci = pairs.loci_of_pairs()
    expected = (values[:, :, loci[:, 0]] * values[:, :, loci[:, 1]]).sum(1)
    torch.testing.assert_close(out, expected)
    assert (loci[:, 0] != loci[:, 1]).all()


def test_block_pairs_reuse_loci_when_the_design_has_few():
    """With fewer loci than blocks need, loci are reused and blocks stay within the design."""
    pairs = BlockPairs(n_loci=5, block_size=16, target_pairs=30, seed=0)
    assert pairs.block_size == 5
    assert pairs.n_blocks == 3
    assert int(pairs.loci.max()) < 5


def test_learned_channel_table_equals_direct_evaluation(batch):
    """Looking channels up per genotype value gives the same result as evaluating every entry."""
    branch = LDBranch(NetConfig(ld_channels=3), ONE.n_loci)
    x = Standardised(batch["genotypes"][:, 0], batch["present"][:, 0])
    table = branch._learned_channels(x)
    het_dev = x.het - 2 * x.freq.unsqueeze(1) * (1 - x.freq.unsqueeze(1))
    direct = branch.channel_net(torch.stack([x.z, het_dev, x.z.pow(2) - 1], -1))
    torch.testing.assert_close(table, direct * x.observed.unsqueeze(-1), atol=1e-5, rtol=1e-4)


def test_network_output_and_loss(batch):
    """The network gives one mixture per dataset and a finite, differentiable loss."""
    net = NeNetwork(preset("small"), ONE)
    mixture = net(batch)
    assert mixture.means.shape == (8, net.config.components)
    loss = net.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)


def test_network_is_invariant_to_the_order_of_individuals(batch):
    """Shuffling individuals leaves the posterior unchanged."""
    net = NeNetwork(preset("small"), ONE).eval()
    shuffled = dict(batch)
    order = torch.randperm(ONE.sample_sizes[0], generator=torch.Generator().manual_seed(3))
    shuffled["genotypes"] = batch["genotypes"][:, :, order]
    with torch.no_grad():
        torch.testing.assert_close(net(shuffled).means, net(batch).means, atol=1e-4, rtol=1e-4)


def test_missing_data_path_matches_complete_path_when_nothing_is_missing(batch):
    """The general (masked) computation agrees with the complete-data shortcut."""
    net = NeNetwork(preset("small"), ONE).eval()
    with_padding = dict(batch)
    # One padded individual forces the masked path; compare against dropping that individual.
    with_padding["genotypes"] = torch.cat(
        [batch["genotypes"], torch.full_like(batch["genotypes"][:, :, :1], -1)], 2
    )
    with_padding["present"] = torch.cat(
        [batch["present"], torch.zeros_like(batch["present"][:, :, :1])], 2
    )
    padded_design = SamplingDesign.one_sample(21, 40)
    padded_net = NeNetwork(preset("small"), padded_design).eval()
    padded_net.load_state_dict(net.state_dict(), strict=False)
    x_full = Standardised(batch["genotypes"][:, 0], batch["present"][:, 0])
    x_pad = Standardised(with_padding["genotypes"][:, 0], with_padding["present"][:, 0])
    assert x_full.complete and not x_pad.complete
    pairs = BlockPairs(40, 8, 50, 0)
    torch.testing.assert_close(x_pad.shared_counts(pairs), x_full.shared_counts(pairs))


@pytest.mark.parametrize("branches", [(b,) for b in BRANCHES])
def test_every_single_branch_network_trains_a_step(batch, branches):
    """Each branch works on its own (as the ablations need)."""
    net = NeNetwork(NetConfig(branches=branches, ld_pairs=64, ld_block=8), ONE)
    net.loss(batch).backward()


def test_kinship_uses_at_most_s_eigenvalues():
    """Asking for more eigenvalues than individuals is capped at S."""
    net = NeNetwork(NetConfig(branches=("kinship",), kinship_eigs=100), ONE)
    assert net.branches["kinship"].n_eigs == 20


TEMPORAL = SamplingDesign.temporal((12, 10, 11), 30, (2, 3))


@pytest.fixture(scope="module")
def temporal_batch():
    """A small simulated batch of temporal datasets (three samples)."""
    return SimulationStream(TEMPORAL, seed=0, batch_size=4).make_batch(0)


@pytest.mark.parametrize("temporal", [(), ("drift",), ("cross",), ("drift", "cross")])
def test_temporal_network_trains_a_step(temporal_batch, temporal):
    """Temporal networks with any subset of the comparison branches give finite gradients."""
    config = NetConfig(temporal=temporal, ld_pairs=64, ld_block=8)
    net = NeNetwork(config, TEMPORAL)
    loss = net.loss(temporal_batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert set(net.temporal) == set(temporal)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_one_sample_network_has_no_temporal_modules():
    """One-sample networks keep the earlier module names, so saved models still load."""
    net = NeNetwork(preset("default"), ONE)
    assert len(net.temporal) == 0
    assert not any(k.startswith("temporal") for k in net.state_dict())


def test_drift_branch_tracks_frequency_change():
    """Larger allele-frequency change between samples means a smaller Fs'-based Ne feature."""
    torch.manual_seed(0)
    s, n_loci = 40, 200
    p = torch.rand(1, 1, n_loci) * 0.6 + 0.2
    present = torch.ones(1, s, dtype=torch.bool)

    def sample(freq):
        return Standardised(
            torch.binomial(torch.full((1, s, n_loci), 2.0), freq.expand(1, s, -1)), present
        )

    branch = DriftBranch(NetConfig())
    small = branch(sample(p), sample((p + 0.01).clamp(0, 1)), 2)
    large = branch(sample(p), sample((p + 0.2 * torch.randn_like(p)).clamp(0.02, 0.98)), 2)
    log_ne = -3  # position of the log Ne scalar in the output
    assert large[0, log_ne] < small[0, log_ne]


def test_drift_branch_scalars_match_hand_computation():
    """The drift scalars equal the documented Fs'-like formula on a two-locus example."""
    present = torch.ones(1, 2, dtype=torch.bool)
    a = Standardised(torch.tensor([[[0.0, 1.0], [2.0, 1.0]]]), present)  # x = 0.5, 0.5
    b = Standardised(torch.tensor([[[2.0, 1.0], [2.0, 2.0]]]), present)  # y = 1.0, 0.75
    out = DriftBranch(NetConfig())(a, b, 2)[0, -3:]
    # fs = sum (x-y)^2 / sum z(1-z) = 0.3125 / 0.421875; harmonic S = 2, so
    # Fs' = (fs (1 - 1/8) - 1/2) / (1 + fs/4) = 0.125 and Ne = gap / (2 Fs') = 8.
    fs = 0.3125 / 0.421875
    expected = [math.log(8) / 5, fs * 10, math.log(2)]
    assert out.tolist() == pytest.approx(expected, rel=1e-5)


def test_initial_mixture_spans_the_prior(batch):
    """Untrained component means start spread around log10 Ne = 2."""
    net = NeNetwork(preset("default"), ONE)
    torch.nn.init.zeros_(net.head.weight)
    means = net(batch).means[0].detach()
    assert float(means.min()) == pytest.approx(1.0)
    assert float(means.max()) == pytest.approx(3.0)
    assert not math.isnan(float(means.mean()))
    assert np.isfinite(means.detach().numpy()).all()


def test_known_chromosomes_network_takes_the_chromosome_number(batch):
    """`known_chromosomes` adds log Chr as an input: needed, and it changes the posterior."""
    network = NeNetwork(replace(preset("small"), known_chromosomes=True), ONE)
    with pytest.raises(ValueError, match="chromosome number"):
        network(batch)  # unlinked data: chromosomes 0
    torch.manual_seed(0)
    few = network({**batch, "chromosomes": torch.full((8,), 2.0)}).means
    many = network({**batch, "chromosomes": torch.full((8,), 64.0)}).means
    assert not torch.allclose(few, many)
    assert preset("default-knownchr").known_chromosomes and not preset("default").known_chromosomes


def _on_map(batch, chromosome, position):
    """The batch with every dataset given the same per-locus map."""
    n = batch["genotypes"].shape[0]
    return {
        **batch,
        "locus_chromosome": torch.as_tensor(chromosome).long().expand(n, -1),
        "locus_position": torch.as_tensor(position).float().expand(n, -1),
    }


def test_map_input_network_takes_each_locus_map(batch):
    """`map_input` needs the map, and loci packed on one chromosome change the posterior."""
    network = NeNetwork(replace(preset("small"), map_input=True), ONE)
    with pytest.raises(ValueError, match="chromosome and position"):
        network(batch)
    loci = ONE.n_loci
    torch.manual_seed(0)
    tight = network(_on_map(batch, [0] * loci, np.linspace(0, 0.1, loci))).means
    apart = network(_on_map(batch, range(loci), [-1.0] * loci)).means
    assert torch.isfinite(tight).all() and not torch.allclose(tight, apart)
    assert preset("default-map").map_input and not preset("default").map_input
    with pytest.raises(ValueError, match="SNP designs"):
        NeNetwork(preset("default-map"), SamplingDesign((20,), 3, (), alleles=(3, 4, 5)))


def test_pair_linkage_gives_haldane_fractions_and_marks_unknown_positions():
    """Same chromosome and Haldane c per pair: 0.5 between chromosomes or without positions."""
    pairs = BlockPairs(4, 4, 6, seed=0)
    x = Standardised(torch.zeros(1, 3, 4, dtype=torch.int8), torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="chromosome and position"):
        x.pair_linkage(pairs)
    x.chromosome = torch.tensor([[0, 0, 0, 1]])
    x.position = torch.tensor([[0.0, 0.01, 1.0, -1.0]])
    same, recombination = x.pair_linkage(pairs)
    expected = {}
    for (a, b), s, c in zip(pairs.loci_of_pairs().tolist(), same[0], recombination[0], strict=True):
        expected[frozenset((a, b))] = (float(s), float(c))
    assert expected[frozenset((0, 1))] == pytest.approx((1.0, (1 - math.exp(-0.02)) / 2))
    assert expected[frozenset((0, 2))] == pytest.approx((1.0, (1 - math.exp(-2)) / 2))
    assert expected[frozenset((0, 3))] == pytest.approx((0.0, 0.5))
    x.position = torch.full((1, 4), -1.0)  # chromosomes only: no positions
    assert torch.all(x.pair_linkage(pairs)[1] == 0.5)


def test_minor_allele_coding_counts_the_pooled_minor_allele():
    """Loci whose counted allele is the major one (pooled over samples) are flipped."""
    from neuralne.nets.model import minor_allele_coding

    # One dataset, two samples of two individuals, three loci.
    g = torch.tensor(
        [[[[2, 0, 1], [2, -1, 1]], [[1, 0, 1], [-1, 2, 1]]]], dtype=torch.int8
    )  # locus 0: 5 of 6 copies (major); locus 1: 2 of 6 (minor); locus 2: 4 of 8 (tie)
    out = minor_allele_coding(g)
    expected = torch.tensor([[[[0, 0, 1], [0, -1, 1]], [[1, 0, 1], [-1, 2, 1]]]], dtype=torch.int8)
    assert torch.equal(out, expected)  # the tied locus stays as counted
    assert torch.equal(minor_allele_coding(out), out)  # idempotent


def test_minor_allele_coding_keeps_invariance_to_individual_order():
    """Regression (review): a tie-break by sample order made the coding depend on row order."""
    from neuralne.nets.model import minor_allele_coding

    g = torch.tensor([[[[0, 2], [2, 2], [1, 0], [-1, 1]]]], dtype=torch.int8)  # locus 0 tied
    order = torch.tensor([1, 0, 3, 2])
    assert torch.equal(minor_allele_coding(g)[:, :, order], minor_allele_coding(g[:, :, order]))


@pytest.mark.parametrize("design", ["one", "temporal"])
def test_network_is_invariant_to_allele_coding(batch, temporal_batch, design):
    """With minor-allele coding, recoding loci's counted allele leaves the posterior as is.

    Loci at exactly 1/2 keep the data's coding (see `minor_allele_coding`), so they are not
    flipped here.
    """
    from neuralne.train.data import flip_alleles

    data, layout = (batch, ONE) if design == "one" else (temporal_batch, TEMPORAL)
    net = NeNetwork(replace(preset("small"), ld_pairs=64, ld_block=8), layout).eval()
    assert net.config.minor_allele
    flipped = dict(data)
    rng = np.random.default_rng(4)
    g = data["genotypes"]
    observed = g >= 0
    copies = torch.where(observed, g, torch.zeros_like(g)).sum((1, 2))
    tied = copies == observed.sum((1, 2))
    flips = torch.from_numpy(rng.random(g.shape[::3]) < 0.5) & ~tied
    flipped["genotypes"] = flip_alleles(data["genotypes"], flips)
    with torch.no_grad():
        torch.testing.assert_close(net(flipped).means, net(data).means)
    old = NeNetwork(replace(net.config, minor_allele=False), layout).eval()
    old.load_state_dict(net.state_dict())
    with torch.no_grad():
        assert not torch.allclose(old(flipped).means, old(data).means)


def test_configs_saved_before_minor_allele_coding_load_without_it():
    """A config dict without the field is an older model's: it loads with the coding off."""
    saved = preset("default").to_dict()
    del saved["minor_allele"]
    assert NetConfig.from_dict(saved).minor_allele is False
    assert NetConfig.from_dict(preset("default").to_dict()).minor_allele is True


def test_initial_mixture_spans_the_training_prior_when_centred(batch):
    """With centre_on_prior the components start over the prior's log10 range (10-1000: 1-3)."""
    net = NeNetwork(preset("default-centred"), ONE, (10.0, 1000.0))
    torch.nn.init.zeros_(net.head.weight)
    means = net(batch).means[0].detach()
    assert float(means.min()) == pytest.approx(1.0)
    assert float(means.max()) == pytest.approx(3.0)
    shifted = NeNetwork(preset("default-centred"), ONE, (100.0, 10000.0))
    torch.nn.init.zeros_(shifted.head.weight)
    assert float(shifted(batch).means[0].detach().min()) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("design", "batch_name", "norms"), [(ONE, "batch", 4), (TEMPORAL, "temporal_batch", 16)]
)
def test_branch_norm_gives_each_branch_output_its_own_layer_norm(
    design, batch_name, norms, request
):
    """One LayerNorm per branch output (4 branches x 3 samples + 2 temporal x 2 pairs = 16)."""
    data = request.getfixturevalue(batch_name)
    net = NeNetwork(replace(preset("default-branchnorm"), ld_pairs=64, ld_block=8), design)
    assert len(net.branch_norms) == norms
    loss = net.loss(data)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_new_network_options_leave_saved_models_unchanged():
    """Off by default: no new parameters, so earlier state dicts load; old configs load off."""
    plain = NeNetwork(preset("default"), ONE)
    assert not any(key.startswith("branch_norms") for key in plain.state_dict())
    old = {k: v for k, v in preset("default").to_dict().items()
           if k not in ("branch_norm", "centre_on_prior")}  # fmt: skip
    config = NetConfig.from_dict(old)
    assert not config.branch_norm and not config.centre_on_prior


def test_sample_size_input_reads_the_individuals_present(batch):
    """One input per sample, from `present`: dropping individuals changes the estimate."""
    net = NeNetwork(replace(preset("small"), sample_size_input=True), ONE)
    net.eval()
    fewer = dict(batch)
    fewer["present"] = batch["present"].clone()
    fewer["present"][:, :, 15:] = False
    fewer["genotypes"] = torch.where(fewer["present"][..., None], batch["genotypes"],
                                     torch.full_like(batch["genotypes"], -1))  # fmt: skip
    with torch.no_grad():
        assert not torch.allclose(net(batch).means, net(fewer).means)
    plain = NeNetwork(preset("small"), ONE)
    assert net.norm.normalized_shape[0] == plain.norm.normalized_shape[0] + 1
