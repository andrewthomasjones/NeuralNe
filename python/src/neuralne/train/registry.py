"""Model registry: trained networks saved with everything needed to trust and reuse them.

Each model lives in `<root>/<design key>/<network name>/` as `model.pt` (weights only) and
`meta.json` (design, prior, simulator config, network config, training config, training summary,
commit SHA, environment). A design is trained once and then reused.
"""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neuralne import COMPATIBILITY, __version__
from neuralne.design import SamplingDesign
from neuralne.io.files import one_at_a_time, read_torch, save_text, save_torch
from neuralne.nets import NeNetwork, NetConfig
from neuralne.provenance import git_commit
from neuralne.simulate import LogUniformPrior, SimulatorConfig
from neuralne.timing import environment_info
from neuralne.train.loop import TrainConfig, TrainResult

logger = logging.getLogger(__name__)

REGISTRY_FORMAT = 1  # bump when the directory layout or metadata change incompatibly
DEFAULT_ROOT = Path("models")


@dataclass
class TrainedModel:
    """A network loaded from the registry, with its metadata.

    Attributes:
        network: The network, in eval mode.
        design: Design it was trained for.
        meta: Everything in meta.json.
    """

    network: NeNetwork
    design: SamplingDesign
    meta: dict[str, Any]


def model_dir(root: str | Path, design: SamplingDesign, name: str) -> Path:
    """Directory of a model in the registry.

    Args:
        root: Registry root.
        design: The model's design.
        name: Network config name.

    Returns:
        `<root>/<design key>/<name>`.
    """
    return Path(root) / design.key() / name


def settings_dir(root: str | Path, prior: LogUniformPrior, simulator: SimulatorConfig) -> Path:
    """Registry root for models trained with non-default simulator settings.

    Models of one design trained under different filters, missing rates or priors must not
    replace each other, so each non-default setting adds a folder: `maf<m>/`, `missing<r>/`
    (or `missing<low>-<high>/` for a range), `chr<C>/` (or `chr<low>-<high>/`) for linked
    training, `age-<table>-<sampling>[-burn<G>]/` for age-structured training, `minS<n>/` for
    training over sample sizes from n up to the design's, `planII/` for sampling plan II, and
    `prior<low>-<high>/`, in that order (all defaults: the root itself).

    Args:
        root: Registry root.
        prior: Training prior.
        simulator: Training simulator settings.

    Returns:
        The root to pass to `model_dir` / `save_model`.
    """
    directory = Path(root)
    if simulator.maf > 0:
        directory /= f"maf{simulator.maf:g}"
    if simulator.missing_label:
        directory /= simulator.missing_label
    if simulator.linkage_label:
        directory /= simulator.linkage_label
    if simulator.age_label:
        directory /= simulator.age_label
    if simulator.sample_size_label:
        directory /= simulator.sample_size_label
    if simulator.plan_label:
        directory /= simulator.plan_label
    if (prior.low, prior.high) != (LogUniformPrior().low, LogUniformPrior().high):
        directory /= f"prior{prior.low:g}-{prior.high:g}"
    return directory


def save_model(
    root: str | Path,
    network: NeNetwork,
    prior: LogUniformPrior,
    simulator: SimulatorConfig,
    train_config: TrainConfig,
    result: TrainResult,
    seed: int,
    calibration: dict[str, float] | None = None,
    provenance: dict | None = None,
) -> Path:
    """Save a trained network and its metadata.

    Args:
        root: Registry root.
        network: The trained network.
        prior: Prior the training data were drawn from.
        simulator: Simulator settings of the training data.
        train_config: Training settings.
        result: Training outcome.
        seed: Seed of the training stream.
        calibration: Held-out calibration scores (`benchmark.score`), if computed.
        provenance: `git_commit()` output taken when training started; read now if None.

    Returns:
        The model directory.
    """
    directory = model_dir(root, network.design, network.config.name)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "registry_format": REGISTRY_FORMAT,
        "compatibility": COMPATIBILITY,
        "neuralne_version": __version__,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        **(provenance if provenance is not None else git_commit()),
        "design": asdict(network.design),
        "network": network.config.to_dict(),
        "prior": asdict(prior),
        "simulator": asdict(simulator),
        "training": asdict(train_config),
        "training_seed": seed,
        "result": result.summary(),
        "calibration": calibration,
        "history": result.history.to_dict(orient="list"),
        "environment": environment_info(),
    }
    if simulator.life_table:
        from neuralne.simulate.storage import AGE_TRUTH

        # Age models record the truth they were trained on (its version changes with it).
        meta["age_truth"] = AGE_TRUTH
    record = json.dumps(meta, indent=2, default=str)
    # Runs with other limits on time or steps share the folder, and the record must not describe
    # another run's weights: whether a model was trained for long enough is read from it.
    with one_at_a_time(directory):
        save_torch(network.state_dict(), directory / "model.pt")
        save_text(record, directory / "meta.json")
    logger.info("Saved model %s to %s", network.config.name, directory)
    return directory


def load_model(directory: str | Path) -> TrainedModel:
    """Load a model saved by `save_model`.

    Args:
        directory: The model directory.

    Returns:
        The model, in eval mode on the CPU.

    Raises:
        FileNotFoundError: If the directory holds no model.
        ValueError: If it was saved in an unsupported registry format.
    """
    directory = Path(directory)
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"no model in {directory} (meta.json missing)")
    meta = json.loads(meta_path.read_text())
    if meta.get("registry_format") != REGISTRY_FORMAT:
        raise ValueError(
            f"model format {meta.get('registry_format')} is not supported (this package reads "
            f"{REGISTRY_FORMAT}); retrain the model"
        )
    design = SamplingDesign(**meta["design"])  # SamplingDesign turns the JSON lists into tuples
    network = NeNetwork(NetConfig.from_dict(meta["network"]), design)
    state = read_torch(directory / "model.pt", map_location="cpu", weights_only=True)
    network.load_state_dict(state)
    network.eval()
    logger.info(
        "Loaded model %s for design %s from %s", network.config.name, design.key(), directory
    )
    return TrainedModel(network, design, meta)
