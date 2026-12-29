"""Tests for the training data streams (simulate-while-train and cache replay)."""

import numpy as np
import pytest
import torch

from neuralne.design import SamplingDesign
from neuralne.simulate import SimulationError, simulate_batch, simulate_indexed
from neuralne.train import CachedStream, CoreBudget, SimulationStream, collate, encode, materialize
from neuralne.train import data as train_data

ONE = SamplingDesign.one_sample(20, 40)
UNEQUAL = SamplingDesign.temporal((10, 15), 30, (2,))


def test_encode_pads_unequal_samples_and_logs_the_target():
    """Unequal samples are padded with -1, marked in `present`; target is log10 Ne."""
    dataset = simulate_indexed(UNEQUAL, seed=1, index=0)
    item = encode(dataset, UNEQUAL)
    assert item["genotypes"].shape == (2, 15, 30)
    assert item["genotypes"].dtype == np.int8
    np.testing.assert_array_equal(item["genotypes"][0, :10], dataset.samples[0])
    assert (item["genotypes"][0, 10:] == -1).all()
    np.testing.assert_array_equal(item["present"].sum(axis=1), [10, 15])
    assert item["target"] == pytest.approx(np.log10(dataset.ne))


def test_collate_stacks_into_tensors():
    """Collated items gain a leading batch dimension and keep their dtypes."""
    items = [encode(simulate_indexed(ONE, 2, i), ONE) for i in range(3)]
    batch = collate(items)
    assert batch["genotypes"].shape == (3, 1, 20, 40)
    assert batch["genotypes"].dtype == torch.int8
    assert batch["target"].shape == (3,)


def test_simulation_stream_batch_holds_its_indexed_datasets():
    """Batch b of size B holds stream datasets bB..bB+B-1."""
    stream = SimulationStream(ONE, seed=3, batch_size=4)
    batch = stream.make_batch(2)
    np.testing.assert_array_equal(batch["index"], [8, 9, 10, 11])
    expected = encode(simulate_indexed(ONE, 3, 9), ONE)
    np.testing.assert_array_equal(batch["genotypes"][1].numpy(), expected["genotypes"])


def test_finite_stream_yields_n_batches_in_order():
    """A finite stream yields exactly n_batches batches, in order."""
    batches = list(SimulationStream(ONE, seed=4, batch_size=2, n_batches=3))
    assert [b["index"].tolist() for b in batches] == [[0, 1], [2, 3], [4, 5]]


def test_stream_is_identical_for_any_number_of_workers():
    """Serial and two-worker loading give the same batches in the same order."""
    stream = SimulationStream(ONE, seed=5, batch_size=3, n_batches=5)
    serial = materialize(stream, CoreBudget(sim_workers=0, trainer_threads=1))
    parallel = materialize(stream, CoreBudget(sim_workers=2, trainer_threads=1))
    assert len(parallel) == 5
    for a, b in zip(serial, parallel, strict=True):
        for key in a:
            torch.testing.assert_close(a[key], b[key])


def test_stream_matches_a_pre_simulated_batch_with_the_same_seed():
    """The stream and simulate_batch agree dataset by dataset for one seed."""
    batch = simulate_batch(ONE, 4, seed=6)
    streamed = SimulationStream(ONE, seed=6, batch_size=4).make_batch(0)
    targets = [np.float32(np.log10(d.ne)) for d in batch.datasets]
    np.testing.assert_array_equal(streamed["target"].numpy(), targets)


def test_failed_simulation_is_skipped_with_a_warning(monkeypatch, caplog):
    """A dataset that fails to simulate is left out of its batch, with a warning."""
    real = train_data.simulate_indexed

    def fail_index_one(design, seed, index, prior, config):
        if index == 1:
            raise SimulationError("too few loci")
        return real(design, seed, index, prior, config)

    monkeypatch.setattr(train_data, "simulate_indexed", fail_index_one)
    batch = SimulationStream(ONE, seed=7, batch_size=3).make_batch(0)
    assert batch["index"].tolist() == [0, 2]
    assert "Skipping dataset 1" in caplog.text


def test_batch_where_every_simulation_fails_raises(monkeypatch):
    """A batch with no successful simulation raises instead of yielding nothing."""

    def always_fail(*_args):
        raise SimulationError("too few loci")

    monkeypatch.setattr(train_data, "simulate_indexed", always_fail)
    with pytest.raises(SimulationError, match="every dataset"):
        SimulationStream(ONE, seed=8, batch_size=2).make_batch(0)


def test_simulation_stream_rejects_bad_batch_size():
    """Batch size must be at least one."""
    with pytest.raises(ValueError, match="batch_size"):
        SimulationStream(ONE, seed=0, batch_size=0)


def test_base_stream_needs_make_batch():
    """The base class leaves make_batch to subclasses."""
    with pytest.raises(NotImplementedError):
        train_data.BatchStream().make_batch(0)


@pytest.fixture(scope="module")
def cached():
    """Ten pre-simulated datasets shared by the cache tests."""
    return simulate_batch(ONE, 10, seed=9).datasets


def test_cached_stream_visits_every_dataset_once_per_epoch_and_reshuffles(cached):
    """Each epoch visits distinct datasets in a new order; the partial batch is dropped."""
    stream = CachedStream(cached, ONE, seed=1, batch_size=3, n_epochs=2)
    batches = list(stream)
    assert len(batches) == 6  # 3 full batches per epoch; the 10th dataset is dropped each epoch
    first = np.concatenate([b["index"].numpy() for b in batches[:3]])
    second = np.concatenate([b["index"].numpy() for b in batches[3:]])
    assert len(set(first)) == 9
    assert len(set(second)) == 9
    assert not np.array_equal(first, second)


def test_cached_stream_targets_match_the_datasets(cached):
    """Cache batches carry the targets of the datasets they index."""
    batch = CachedStream(cached, ONE, seed=2, batch_size=4).make_batch(5)
    for index, target in zip(batch["index"], batch["target"], strict=True):
        assert target == pytest.approx(np.log10(cached[int(index)].ne))


def test_cached_stream_is_reproducible_and_endless_by_default(cached):
    """Same seed, same order; no n_epochs means an endless stream."""
    a = CachedStream(cached, ONE, seed=3, batch_size=5)
    b = CachedStream(cached, ONE, seed=3, batch_size=5)
    assert a.n_batches is None
    torch.testing.assert_close(a.make_batch(7)["index"], b.make_batch(7)["index"])


@pytest.mark.parametrize("batch_size", [0, 11])
def test_cached_stream_rejects_bad_batch_size(cached, batch_size):
    """Batch size must be between 1 and the number of cached datasets."""
    with pytest.raises(ValueError, match="batch_size"):
        CachedStream(cached, ONE, seed=0, batch_size=batch_size)


def test_cached_stream_reuses_the_epoch_order_within_an_epoch(cached):
    """The epoch permutation is drawn once per epoch, not once per batch."""
    stream = CachedStream(cached, ONE, seed=4, batch_size=3)
    stream.make_batch(0)
    first = stream._epoch_order[1]
    stream.make_batch(1)
    assert stream._epoch_order[1] is first
    stream.make_batch(3)  # next epoch
    assert stream._epoch_order[0] == 1


def test_pool_stream_reshuffles_every_epoch_and_covers_the_pool():
    """Each epoch regroups every pooled dataset into new batches, reproducibly."""
    from neuralne.train.data import PoolStream

    pool = [{"target": torch.arange(4.0) + 4 * b, "x": torch.ones(4, 2) * b} for b in range(3)]
    stream = PoolStream(pool, seed=1, batch_size=4)
    assert stream.per_epoch == 3
    first = torch.cat([stream.make_batch(n)["target"] for n in range(3)])
    second = torch.cat([stream.make_batch(n)["target"] for n in range(3, 6)])
    assert sorted(first.tolist()) == sorted(second.tolist()) == list(range(12))
    assert not torch.equal(first, second)
    again = PoolStream(pool, seed=1, batch_size=4)
    assert torch.equal(again.make_batch(4)["target"], stream.make_batch(4)["target"])
    # Keys stay aligned: row i's x is its batch number, as for its target.
    batch = stream.make_batch(0)
    assert torch.equal(batch["x"][:, 0], torch.div(batch["target"], 4, rounding_mode="floor"))
    with pytest.raises(ValueError, match="batch_size"):
        PoolStream(pool, seed=1, batch_size=13)


def _genotype_pool(chromosomes: float = 0.0) -> list[dict[str, torch.Tensor]]:
    """Two batches of 4 temporal datasets (2 samples, 3 individuals, 5 loci), some missing."""
    rng = np.random.default_rng(3)
    pools = []
    for b in range(2):
        genotypes = torch.from_numpy(rng.integers(-1, 3, size=(4, 2, 3, 5)).astype(np.int8))
        pools.append({
            "genotypes": genotypes,
            "target": torch.arange(4.0) + 4 * b,
            "chromosomes": torch.full((4,), chromosomes),
        })  # fmt: skip
    return pools


def test_pool_stream_flips_alleles_consistently_across_samples():
    """Flip recodes g -> 2 - g at the same loci in every sample, keeping missing as is."""
    from neuralne.train.data import PoolStream

    pool = _genotype_pool()
    plain = PoolStream(pool, seed=2, batch_size=4).make_batch(1)
    flipped = PoolStream(pool, seed=2, batch_size=4, augment=["flip"]).make_batch(1)
    assert torch.equal(plain["target"], flipped["target"])  # same datasets, same order
    g, f = plain["genotypes"], flipped["genotypes"]
    assert torch.equal(g < 0, f < 0)
    recoded = torch.where(g >= 0, f == 2 - g, torch.ones_like(g, dtype=torch.bool))
    # Per dataset and locus, every observed genotype is either all kept or all recoded.
    kept = torch.where(g >= 0, f == g, torch.ones_like(g, dtype=torch.bool))
    per_locus = kept.all(dim=(1, 2)) | recoded.all(dim=(1, 2))
    assert per_locus.all()
    assert not torch.equal(f, g)
    again = PoolStream(pool, seed=2, batch_size=4, augment=["flip"]).make_batch(1)
    assert torch.equal(again["genotypes"], f)  # reproducible
    assert not torch.equal(
        PoolStream(pool, seed=2, batch_size=4, augment=["flip"]).make_batch(3)["genotypes"],
        PoolStream(pool, seed=2, batch_size=4).make_batch(3)["genotypes"],
    )


def test_pool_stream_permutes_loci_per_dataset():
    """Permute reorders each dataset's loci, the same order in all its samples."""
    from neuralne.train.data import PoolStream

    pool = _genotype_pool()
    plain = PoolStream(pool, seed=5, batch_size=4).make_batch(0)["genotypes"]
    permuted = PoolStream(pool, seed=5, batch_size=4, augment=["permute"]).make_batch(0)
    permuted = permuted["genotypes"]
    assert not torch.equal(plain, permuted)
    for d in range(4):
        columns = [plain[d, :, :, j] for j in range(5)]
        for j in range(5):
            # Each new column is one of the old ones, whole (both samples at once).
            assert any(torch.equal(permuted[d, :, :, j], c) for c in columns)
    assert torch.equal(permuted.sort(dim=3).values, plain.sort(dim=3).values)


def test_pool_stream_refuses_bad_augmentation():
    """Unknown augmentations, and permuting loci that carry positions, are refused."""
    from neuralne.train.data import PoolStream

    with pytest.raises(ValueError, match="unknown augmentation"):
        PoolStream(_genotype_pool(), seed=1, batch_size=4, augment=["mask"])
    with pytest.raises(ValueError, match="unlinked"):
        PoolStream(_genotype_pool(chromosomes=26.0), seed=1, batch_size=4, augment=["permute"])
    PoolStream(_genotype_pool(chromosomes=26.0), seed=1, batch_size=4, augment=["flip"])
