"""Tests for saving and loading simulation batches."""

import json

import numpy as np
import pytest

from neuralne.design import SamplingDesign
from neuralne.simulate import (
    LogUniformPrior,
    SimulatorConfig,
    load_batch,
    save_batch,
    simulate_batch,
)


def test_round_trip_preserves_everything(tmp_path):
    """Genotypes, targets, design, config, prior, seed and timing survive a round trip."""
    design = SamplingDesign.temporal((10, 12), 30, (2,))
    batch = simulate_batch(
        design, 6, seed=4, prior=LogUniformPrior(15, 40), config=SimulatorConfig(maf=0.1)
    )
    path = save_batch(tmp_path / "batch", batch)
    assert path.suffix == ".npz"
    loaded = load_batch(path)
    # Durations differ between datasets, so transitions are stored padded and must come back.
    assert len({len(d.transition_ne) for d in batch.datasets}) > 1
    assert loaded.design == design
    assert loaded.config == batch.config
    assert loaded.prior == batch.prior
    assert loaded.seed == 4
    assert loaded.timing.wall_s == pytest.approx(batch.timing.wall_s)
    for a, b in zip(batch.datasets, loaded.datasets, strict=True):
        assert a.ne == b.ne
        assert a.nominal_ne == b.nominal_ne
        np.testing.assert_array_equal(a.transition_ne, b.transition_ne)
        assert a.loci_simulated == b.loci_simulated
        for x, y in zip(a.samples, b.samples, strict=True):
            np.testing.assert_array_equal(x, y)
            assert y.dtype == np.int8


def test_metadata_records_environment(tmp_path):
    """The file carries the environment snapshot for later timing comparisons."""
    path = save_batch(tmp_path / "b.npz", simulate_batch(SamplingDesign.one_sample(8, 20), 1, 0))
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
    assert "cpu_model" in meta["environment"]
    assert meta["neuralne_version"]


def test_rejects_unknown_format_version(tmp_path):
    """Files from an incompatible format version are refused."""
    path = save_batch(tmp_path / "b.npz", simulate_batch(SamplingDesign.one_sample(8, 20), 1, 0))
    with np.load(path) as f:
        arrays = {k: f[k] for k in f.files}
    meta = json.loads(str(arrays["meta"]))
    meta["format_version"] = 999
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="format version"):
        load_batch(path)


def test_old_format_is_refused_with_a_regenerate_hint(tmp_path, monkeypatch):
    """Files from an older format version tell the user to regenerate them."""
    from neuralne.simulate import storage

    path = save_batch(tmp_path / "old", simulate_batch(SamplingDesign.one_sample(8, 20), 1, 0))
    monkeypatch.setattr(storage, "FORMAT_VERSION", 99)
    with pytest.raises(ValueError, match="regenerate"):
        load_batch(path)


def test_round_trip_keeps_each_datasets_chromosome_number(tmp_path):
    """Linked datasets drawn over a chromosome range keep their own number through a round trip."""
    pytest.importorskip("msprime")
    config = SimulatorConfig(chromosome_range=(2, 8), founders="coalescent")
    batch = simulate_batch(SamplingDesign.one_sample(10, 20), 6, seed=5, config=config)
    loaded = load_batch(save_batch(tmp_path / "linked", batch))
    assert [d.chromosomes for d in loaded.datasets] == [d.chromosomes for d in batch.datasets]
    assert all(2 <= d.chromosomes <= 8 for d in loaded.datasets)
