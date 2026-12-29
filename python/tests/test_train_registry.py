"""Tests for the model registry's settings folders."""

from pathlib import Path

from neuralne.simulate import LogUniformPrior, SimulatorConfig
from neuralne.train.registry import settings_dir


def test_settings_dir_defaults_and_order():
    """Defaults keep the root; non-defaults add maf, missing and prior folders in that order."""
    root = Path("models")
    assert settings_dir(root, LogUniformPrior(), SimulatorConfig()) == root
    custom = settings_dir(
        root, LogUniformPrior(50, 10000), SimulatorConfig(maf=0.05, missing_rate=0.1)
    )
    assert custom == root / "maf0.05" / "missing0.1" / "prior50-10000"
    linked = SimulatorConfig(maf=0.05, chromosome_range=(4, 64), founders="coalescent")
    assert settings_dir(root, LogUniformPrior(), linked) == root / "maf0.05" / "chr4-64"
    fixed = SimulatorConfig(missing_rate=0.1, chromosomes=10, founders="coalescent")
    assert settings_dir(root, LogUniformPrior(), fixed) == root / "missing0.1" / "chr10"


def test_pool_keys_ignore_a_default_burn_in():
    """Regression: adding `burn_in` must not change the keys of existing pools and checkpoints.

    Pools written before the field existed hash the other fields
    only; a non-default burn-in gets a key of its own.
    """
    from dataclasses import asdict

    from neuralne.train.fit import simulator_settings

    config = SimulatorConfig(maf=0.05)
    settings = simulator_settings(config)
    assert "burn_in" not in settings
    maps = ("map_chromosome", "map_position", "map_lengths")  # left out without a map
    assert settings == {
        k: v
        for k, v in asdict(config).items()
        if k
        not in (
            "burn_in",
            "founder_power",
            "min_sample_size",
            "het_artifact_loci",
            "het_artifact_rate",
            "sampling_plan",
            *maps,
        )
    }
    assert "age_truth" not in settings


def test_plan_ii_models_and_pools_are_kept_apart():
    """Plan II models file under planII/ and hash their own pools; Plan I keeps its old keys."""
    from neuralne.train.fit import simulator_settings

    root = Path("models")
    plan_ii = SimulatorConfig(maf=0.05, sampling_plan="II")
    assert settings_dir(root, LogUniformPrior(), plan_ii) == root / "maf0.05" / "planII"
    assert "sampling_plan" not in simulator_settings(SimulatorConfig())
    assert simulator_settings(plan_ii)["sampling_plan"] == "II"
