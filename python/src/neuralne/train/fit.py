"""Train, calibrate and register an NPE network for one design: what `neuralne train` runs.

The three data sources never overlap: training streams from `seed`, model selection uses
`VALIDATION_SEED`, and the calibration scores saved with the model come from `CALIBRATION_SEED`,
which played no part in training or choosing the weights.
"""

import contextlib
import hashlib
import json
import logging
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from neuralne.benchmark import score
from neuralne.design import SamplingDesign
from neuralne.estimators.npe import posterior_table
from neuralne.io.files import DamagedFileError, read_torch, save_torch
from neuralne.nets import NeNetwork, NetConfig
from neuralne.provenance import git_commit
from neuralne.simulate import LogUniformPrior, SimulatorConfig, warn_skipped
from neuralne.simulate.storage import AGE_TRUTH
from neuralne.timing import environment_info
from neuralne.train.data import AUGMENTATIONS, VALIDATION_SEED, PoolStream, SimulationStream
from neuralne.train.loop import CoreBudget, TrainConfig, TrainResult, materialize, train
from neuralne.train.registry import save_model

logger = logging.getLogger(__name__)

CALIBRATION_SEED = 1_000_033  # held-out calibration data; distinct from VALIDATION_SEED
# Rounds of batches per saved part of a pool being simulated: a part is this many batches per
# simulator worker, so every worker has the same share and none idles at a part's end.
POOL_ROUNDS = 4
MAP_ENCODING = 2  # version of the map arrays in encoded batches (see `simulated_pool`)
MAP_FIELDS = ("map_chromosome", "map_position", "map_lengths")
# Starvation (share of training time spent waiting for simulations) above which a run without a
# cap is called simulation-bound and `--max-simulations` is suggested. Cheap designs (unlinked
# SNPs) wait little; for the slow ones (linked loci, microsatellites) a capped pool is faster.
SIMULATION_BOUND = 0.5
# On one core simulations run one after another with training, so a smaller share still slows it.
SINGLE_CORE_BOUND = 0.2
SUGGESTED_CAP = 10_000


@dataclass
class FitResult:
    """Outcome of `fit_design`.

    Attributes:
        directory: Registry directory of the saved model.
        network: The trained network (best validation weights).
        result: Training outcome.
        calibration: Held-out scores from `benchmark.score`.
    """

    directory: Path
    network: NeNetwork
    result: TrainResult
    calibration: dict[str, float]


def simulator_settings(simulator: SimulatorConfig) -> dict:
    """Simulator settings as hashed into pool and checkpoint keys.

    Settings added later are left out at their default, so caches written before they
    existed keep their keys (a 3-hour pool is not simulated again for a new field).

    Args:
        simulator: Simulator settings.

    Returns:
        `asdict(simulator)` without `burn_in` when it is 0 or the map fields when there is
        no map, and with the age-structured truth's version (`storage.AGE_TRUTH`) for
        age-structured settings.
    """
    settings = asdict(simulator)
    if not simulator.burn_in:
        del settings["burn_in"]
    if simulator.founder_power == 1:
        del settings["founder_power"]  # added later: earlier caches keep their keys
    # The map fields came after some pools were cached; left in when empty, they would give
    # those pools new keys.
    # Map simulators keep every map field (a chromosomes-only map has no positions), so their
    # keys are as before.
    if not simulator.has_map:
        for name in MAP_FIELDS:
            del settings[name]
    if not simulator.min_sample_size:
        del settings["min_sample_size"]  # added later: earlier caches keep their keys
    if not simulator.het_artifact:
        del settings["het_artifact_loci"]  # added later: earlier caches keep their keys
        del settings["het_artifact_rate"]
    if simulator.sampling_plan == "I":
        del settings["sampling_plan"]  # added later: earlier caches keep their keys
    if simulator.life_table:
        # Age pools hold their truth: a change of truth must not replay an older pool.
        settings["age_truth"] = AGE_TRUTH
    return settings


def _pool_path(pool_dir: str | Path, design: SamplingDesign, settings: dict) -> Path:
    """Cache file of a pool or held-out set: the design key and a hash of its settings.

    Args:
        pool_dir: Folder of cached batches.
        design: The design.
        settings: Everything that determines the batches.

    Returns:
        `<pool_dir>/<design key>_<16 hex digits>.pt`.
    """
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    return Path(pool_dir) / f"{design.key()}_{key}.pt"


# Network options added after checkpoints existed; left out of the key while off.
LATER_NET_OPTIONS = ("branch_norm", "centre_on_prior", "sample_size_input")


def net_key(net: NetConfig) -> dict:
    """The network's part of a checkpoint key.

    Args:
        net: Network config.

    Returns:
        The config as a dict, without the later options that are off, so checkpoints written
        before those options existed keep their keys.
    """
    return {k: v for k, v in asdict(net).items() if not (k in LATER_NET_OPTIONS and not v)}


def suggest_cap(
    starvation: float,
    capped: bool,
    budget: CoreBudget | None = None,
    cores: int | None = None,
) -> bool:
    """Warn when a run on fresh simulations was simulation-bound, with what to change next time.

    Waiting can also come from too few simulator workers rather than slow simulation:
    `CoreBudget.auto` gives the workers a quarter of the cores and the trainer half, so a quarter
    is often idle. When cores were left over, more workers are suggested before the cap.

    Args:
        starvation: Share of the training time spent waiting for simulations.
        capped: Whether the run already replayed (a pool or a simulation cap).
        budget: The run's core split; None leaves the worker advice out.
        cores: Usable cores; defaults to those this process may use.

    Returns:
        Whether the suggestion was logged.
    """
    single = budget is not None and budget.sim_workers == 0 and budget.trainer_threads == 1
    if capped or starvation <= (SINGLE_CORE_BOUND if single else SIMULATION_BOUND):
        return False
    split, first = "", ""
    if budget is not None:
        cores = cores or environment_info()["usable_cpus"] or 1
        spare = cores - budget.sim_workers - budget.trainer_threads
        split = (f" (simulator workers: {budget.sim_workers}, trainer threads: "
                 f"{budget.trainer_threads}, cores: {cores})")  # fmt: skip
        if single:
            logger.warning(
                "Training waited for simulations %.0f%% of the time%s. Next time, more cores "
                "would likely train faster: on one core simulations and training run one after "
                "the other",
                100 * starvation,
                split,
            )
            return True
        if spare > 0:
            # More workers help only up to the idle cores (a few times faster at most), far
            # short of what a cap gives on slow designs, so the cap is still offered after.
            first = (f"first try --sim-workers {budget.sim_workers + spare} to use the "
                     f"{spare} idle cores; if it still waits, ")  # fmt: skip
    cap = f"--max-simulations {SUGGESTED_CAP}"
    logger.warning(
        "Training waited for simulations %.0f%% of the time%s. Next time, %s%s would likely "
        "train faster (fresh simulations up to the cap, then replay)",
        100 * starvation,
        split,
        first,
        cap,
    )
    return True


def fit_design(
    design: SamplingDesign,
    net: NetConfig,
    train_config: TrainConfig,
    root: str | Path,
    seed: int = 0,
    batch_size: int = 64,
    n_validation: int = 1024,
    n_calibration: int = 1024,
    prior: LogUniformPrior | None = None,
    simulator: SimulatorConfig | None = None,
    budget: CoreBudget | None = None,
    pool: int | None = None,
    pool_dir: str | Path = Path(".cache") / "pools",
    augment: Sequence[str] = (),
    checkpoint_dir: str | Path | None = Path(".cache") / "checkpoints",
    simulation_cap: int | None = None,
) -> FitResult:
    """Train a network for a design on fresh simulations, calibrate it, and save it.

    Args:
        design: One-sample design to train for.
        net: Network config.
        train_config: Training settings (stopping rule, budget, device).
        root: Registry root.
        seed: Seed of the training stream (must differ from the validation/calibration seeds).
        batch_size: Datasets per batch.
        n_validation: Validation datasets (rounded up to whole batches).
        n_calibration: Held-out calibration datasets (rounded up to whole batches).
        prior: Prior on Ne; defaults to `LogUniformPrior()`.
        simulator: Simulator settings; defaults to `SimulatorConfig()`.
        budget: Core split; defaults to `CoreBudget.auto()`.
        pool: If set, train on a fixed pool of about this many datasets, simulated once and
            replayed in reshuffled epochs (`PoolStream`), instead of fresh simulations: for
            slow simulators (linked loci). The pool is cached in `pool_dir` under a key of
            its settings, so models trained on the same simulations share it.
        pool_dir: Folder of cached pools.
        augment: With a pool or a simulation cap, transformations applied to each replayed
            batch that leave Ne unchanged ("flip", "permute"; `PoolStream`).
        checkpoint_dir: Folder for the training checkpoint, under a key of everything that
            determines the run except its budgets, device and prefetching (and patience
            without learning-rate cuts), so an interrupted run with the same settings resumes
            (also with a larger budget);
            removed once the model is saved.
            None for no checkpoints.
        simulation_cap: If set, train on fresh simulations until about this many have been
            drawn (rounded up to whole batches), then, if training has not stopped, replay
            those in reshuffled epochs (`PoolStream`). A run that stops before the cap is a
            fresh run. The drawn batches are cached as the pool of the same simulations, so a
            run resumed while replaying reads them instead of simulating them again; one
            interrupted before the cap simulates them again at the switch. They are all kept in
            memory until the cap (the size is logged with the first batch).

    Returns:
        The saved model's directory, the network, the training result and calibration scores.

    Raises:
        ValueError: If the training seed collides with a held-out seed, an augmentation is
            unknown or (permute) needs unlinked loci, augmentation is asked without a pool or
            cap, both a pool and a cap are given, or the cap is below one batch.
    """
    if seed in (VALIDATION_SEED, CALIBRATION_SEED):
        raise ValueError(f"training seed {seed} is reserved for held-out data")
    if pool and simulation_cap:
        raise ValueError("give a pool or a simulation cap, not both")
    if simulation_cap is not None and simulation_cap < batch_size:
        raise ValueError(f"simulation cap {simulation_cap} is below one batch ({batch_size})")
    if augment and not (pool or simulation_cap):
        raise ValueError(
            "augmentation transforms replayed batches: give a pool size or simulation cap too"
        )
    prior = prior or LogUniformPrior()
    simulator = simulator or SimulatorConfig()
    budget = budget or CoreBudget.auto()
    # Checked now, not when the replay starts: with a cap that can be hours of training later.
    unknown = set(augment) - set(AUGMENTATIONS)
    if unknown:
        raise ValueError(f"unknown augmentation {sorted(unknown)}; use {AUGMENTATIONS}")
    if "permute" in augment and (
        simulator.chromosomes or simulator.chromosome_range or simulator.has_map
    ):
        raise ValueError("locus permutation needs unlinked loci; these simulations have positions")

    def held_out(stream_seed: int, n: int, data: str) -> list:
        """Materialize a fixed held-out set of about n datasets (cached alongside a pool)."""
        if pool:
            return simulated_pool(
                design, stream_seed, batch_size, n, prior, simulator, budget, pool_dir, data
            )
        n_batches = -(-n // batch_size)
        stream = SimulationStream(
            design, stream_seed, batch_size, prior, simulator, n_batches=n_batches
        )
        # Nothing trains while held-out sets are simulated: use the trainer's cores too.
        return materialize(stream, budget.simulation_only(), data)

    # Provenance as training starts: a long run can outlive commits or edits in the checkout.
    provenance = git_commit()
    if provenance.get("dirty"):
        # The commit is recorded, but not the uncommitted changes: such a model can't be
        # traced exactly to its code.
        logger.warning("Training from a checkout with uncommitted changes: the model records "
                       "commit %s but not the changes; commit first for a results run",
                       provenance.get("commit"))  # fmt: skip
    logger.info("Fitting %s for design %s", net.name, design.key())
    # Simulation outside the training loop is part of the cost of a model; a pool or
    # held-out set read from the cache costs only the read.
    start = time.perf_counter()
    validation = held_out(VALIDATION_SEED, n_validation, "validation")
    calibration_set = held_out(CALIBRATION_SEED, n_calibration, "calibration")
    provenance["held_out_s"] = time.perf_counter() - start
    # Said before training, whose own simulations will miss about the same share.
    held = [*validation, *calibration_set]
    warn_skipped(len(held) * batch_size - sum(len(batch["index"]) for batch in held),
                 len(held) * batch_size)  # fmt: skip
    # The weights are drawn here, before training seeds torch, so they need their own seed to
    # follow the run's (else the same seed gives different initial weights in each process).
    torch.manual_seed(train_config.seed)
    network = NeNetwork(net, design, (prior.low, prior.high))
    if pool:
        start = time.perf_counter()
        batches = simulated_pool(design, seed, batch_size, pool, prior, simulator, budget, pool_dir)
        provenance["pool_s"] = time.perf_counter() - start
        stream = PoolStream(batches, seed, batch_size, augment)
        provenance["pool"] = pool
        if augment:
            provenance["augment"] = list(augment)
        # The pool is in memory: replay it in the trainer's process, not in loader workers.
        train_budget = CoreBudget(sim_workers=0, trainer_threads=budget.trainer_threads)
    else:
        n_batches = -(-simulation_cap // batch_size) if simulation_cap else None
        stream = SimulationStream(design, seed, batch_size, prior, simulator, n_batches=n_batches)
        train_budget = budget
    if simulation_cap:
        provenance["simulation_cap"] = simulation_cap
        if augment:
            provenance["augment"] = list(augment)

    def replay(kept: list | None) -> PoolStream:
        """Replay the capped simulations: those kept in memory, or the cached pool.

        Args:
            kept: The fresh batches drawn up to the cap, or None if they are not all in memory.

        Returns:
            The replay stream.
        """
        if kept is None:
            logger.warning("Replay after a resume: reading (or simulating again) the first "
                           "%d datasets", simulation_cap)  # fmt: skip
            kept = simulated_pool(design, seed, batch_size, simulation_cap, prior,
                                  simulator, budget, pool_dir)  # fmt: skip
        else:
            path = pool_path(design, seed, batch_size, simulation_cap, prior, simulator,
                             pool_dir)  # fmt: skip
            if not path.exists():
                # They are the stream's first batches, i.e. the pool of the same size.
                save_torch(kept, path)
                logger.info("Cached the %d capped batches as pool %s", len(kept), path)
        return PoolStream(kept, seed, batch_size, augment)

    checkpoint = None
    if checkpoint_dir is not None:
        # Budgets, the device and prefetching are left out: a resumed run may be given more
        # time or moved, and none of them changes the result. Without learning-rate cuts the
        # patience only decides when to stop, so it is left out too, and the cut settings
        # with it, so earlier checkpoints keep their keys; with cuts it shapes the run.
        omit = {"max_steps", "max_seconds", "max_simulations", "device", "prefetch_factor"}
        if train_config.lr_cuts == 0:
            omit |= {"patience", "lr_cuts", "lr_factor"}
        run = {key: value for key, value in asdict(train_config).items() if key not in omit}
        settings = {"design": asdict(design), "net": net_key(net), "train": run, "seed": seed,
                    "batch_size": batch_size, "n_validation": n_validation, "pool": pool,
                    "prior": asdict(prior),
                    "simulator": simulator_settings(simulator)}  # fmt: skip
        if augment:  # absent when unused, so earlier checkpoints keep their keys
            settings["augment"] = sorted(augment)
        if simulation_cap:  # likewise
            settings["simulation_cap"] = simulation_cap
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
        checkpoint = Path(checkpoint_dir) / f"{design.key()}_{net.name}_{key}.pt"
    result = train(
        network,
        stream,
        validation,
        train_config,
        train_budget,
        checkpoint,
        replay if simulation_cap else None,
    )

    suggest_cap(result.starvation, capped=bool(pool or simulation_cap), budget=train_budget)
    network.cpu()
    calibration = score(posterior_table(network, calibration_set), (prior.low, prior.high))
    logger.info(
        "Calibration on %d held-out datasets: RMSE %.3f, coverage 90/95/99 = %.3f/%.3f/%.3f",
        int(calibration["n"]),
        calibration["rmse"],
        calibration["coverage_90"],
        calibration["coverage_95"],
        calibration["coverage_99"],
    )
    directory = save_model(
        root, network, prior, simulator, train_config, result, seed, calibration, provenance
    )
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)  # the model is saved: nothing left to resume
    return FitResult(directory, network, result, calibration)


def _pool_settings(
    design: SamplingDesign,
    seed: int,
    batch_size: int,
    size: int,
    prior: LogUniformPrior,
    simulator: SimulatorConfig,
) -> dict:
    """Everything that determines a pool's batches, hashed into its cache key.

    Args:
        design: Sampling design.
        seed: Seed of the stream.
        batch_size: Datasets per batch.
        size: About this many datasets (rounded up to whole batches).
        prior: Prior on Ne.
        simulator: Simulator settings.

    Returns:
        The settings.
    """
    settings = {"design": asdict(design), "seed": seed, "batch_size": batch_size,
                "n_batches": -(-size // batch_size), "prior": asdict(prior),
                "simulator": simulator_settings(simulator)}  # fmt: skip
    if simulator.has_map:
        # Pools hold encoded batches: map pools written before `encode` carried each locus's
        # map lack it, so they get a key of their own. Other pools keep theirs (and stay valid).
        settings["encoding"] = MAP_ENCODING
    return settings


def pool_path(
    design: SamplingDesign,
    seed: int,
    batch_size: int,
    size: int,
    prior: LogUniformPrior,
    simulator: SimulatorConfig,
    pool_dir: str | Path,
) -> Path:
    """Cache file of the pool `simulated_pool` builds for these settings (current key).

    Args:
        design: Sampling design.
        seed: Seed of the stream.
        batch_size: Datasets per batch.
        size: About this many datasets (rounded up to whole batches).
        prior: Prior on Ne.
        simulator: Simulator settings.
        pool_dir: Folder of cached batches.

    Returns:
        The path.
    """
    return _pool_path(
        pool_dir, design, _pool_settings(design, seed, batch_size, size, prior, simulator)
    )


def simulated_pool(
    design: SamplingDesign,
    seed: int,
    batch_size: int,
    size: int,
    prior: LogUniformPrior,
    simulator: SimulatorConfig,
    budget: CoreBudget,
    pool_dir: str | Path,
    data: str = "training",
) -> list:
    """Encoded batches of a stream: loaded from the cache, or simulated in parallel and cached.

    Used for the training pool and, with a pool, the held-out sets too (linked simulations are
    slow, and models trained on the same simulations share them).

    Args:
        design: Sampling design.
        seed: Seed of the stream (the batches are its first datasets).
        batch_size: Datasets per batch.
        size: About this many datasets (rounded up to whole batches).
        prior: Prior on Ne.
        simulator: Simulator settings.
        budget: Core split; nothing trains while a pool is simulated, so its trainer
            threads become simulator workers too (`CoreBudget.simulation_only`).
        pool_dir: Folder of cached batches.
        data: Which datasets these are, for progress: "validation", "calibration" or
            "training".

    Returns:
        The encoded batches.
    """
    n_batches = -(-size // batch_size)
    settings = _pool_settings(design, seed, batch_size, size, prior, simulator)
    path = _pool_path(pool_dir, design, settings)
    if not simulator.has_map:
        # Pools cached while empty map fields were still hashed (between the map feature and
        # this fix) are found under their old key, finished or in parts.
        legacy = dict(settings, simulator={**settings["simulator"],
                                           **{name: () for name in MAP_FIELDS}})  # fmt: skip
        old_path = _pool_path(pool_dir, design, legacy)
        # The earlier key wins when it holds the finished pool and the new one does not, or
        # when only it has been started.
        started = path.exists() or path.with_suffix(".parts").exists()
        if not path.exists() and (
            old_path.exists() or (not started and old_path.with_suffix(".parts").exists())
        ):
            logger.info("Pool cached under its earlier key: %s", old_path)
            path = old_path
    if path.exists():
        try:
            batches = read_torch(path)
        except (DamagedFileError, OSError) as error:
            logger.warning("Cached batches %s are unreadable (%s); simulating again", path, error)
        else:
            logger.info("Read %d cached batches from %s", len(batches), path)
            with contextlib.suppress(OSError):  # a folder that can only be read
                path.touch()  # simulations are kept by when they were last used
            return batches
    logger.info("Simulating %d datasets (seed %d) to cache", n_batches * batch_size, seed)
    # Simulated in chunks, each saved as it completes, so an interrupted pool resumes at its
    # first missing chunk instead of starting over (a linked pool can take hours).
    parts = path.with_suffix(".parts")
    sim_budget = budget.simulation_only()
    chunk_size = POOL_ROUNDS * max(1, sim_budget.sim_workers)
    batches = []
    # Parts saved by an earlier run (possibly with another worker count, so other part sizes)
    # are reused while they continue the pool without a gap; part names give their first batch.
    for part in sorted(parts.glob("*.pt")):
        if int(part.stem) != len(batches):
            break
        try:
            batches += read_torch(part)
        except (DamagedFileError, OSError) as error:
            logger.warning("Pool part %s is unreadable (%s); simulating again", part, error)
            break
        logger.info("Read pool batches %d-%d from %s", int(part.stem), len(batches) - 1, part)
    while len(batches) < n_batches:
        first = len(batches)
        stream = SimulationStream(design, seed, batch_size, prior, simulator,
                                  n_batches=min(first + chunk_size, n_batches))  # fmt: skip
        stream.start = first
        stream.total = n_batches  # for the log
        chunk = materialize(stream, sim_budget, data)
        if len(chunk) != stream.n_batches - first:
            raise RuntimeError(f"pool part from batch {first} has {len(chunk)} batches, "
                               f"expected {stream.n_batches - first}")  # fmt: skip
        part = parts / f"{first:06d}.pt"
        try:
            save_torch(chunk, part)  # recreates the folder if a run sharing this pool removed it
        except OSError as error:
            # A run that removes the folder while a part is being saved has saved the whole pool
            # first. Then nothing is lost, since parts only serve to resume.
            if not path.exists():
                raise
            logger.warning("Could not save pool part %s: %s", part, error)
        batches += chunk
        logger.info("Simulated pool batches %d-%d of %d", first, len(batches) - 1, n_batches)
    save_torch(batches, path)
    logger.info("Wrote %d batches to %s", len(batches), path)
    # The whole pool is saved: its parts are no longer needed (another run may have gone first).
    shutil.rmtree(parts, ignore_errors=True)
    return batches
