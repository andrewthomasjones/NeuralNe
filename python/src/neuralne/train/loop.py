"""Training loop: simulate while training, core budget, stopping rules, timings.

The trainer consumes batches from a `BatchStream` through a DataLoader whose worker processes
simulate and encode the data. It records how long it waited for data (queue starvation), and
stops on a validation-loss plateau or on a step, wall-clock or simulation budget, whichever comes
first. The weights with the best validation loss are restored at the end. The optimiser is AdamW
(Loshchilov & Hutter 2019), with the norm of the gradient clipped (Pascanu et al. 2013).
"""

import contextlib
import copy
import logging
import math
import multiprocessing
import signal
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any, Protocol

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data._utils import signal_handling

from neuralne.io.files import DamagedFileError, read_torch, save_torch
from neuralne.timing import TimingRecord, environment_info, timed
from neuralne.train.data import VALIDATION_SEED, BatchStream, SimulationStream

logger = logging.getLogger(__name__)

WORKER_EXIT_TIMEOUT_S = 5.0  # longest wait for terminated workers to be reaped
QUEUE_CLOSE_TIMEOUT_S = 1.0  # longest wait for their queues to close, which takes no time
PROGRESS_EVERY_STEPS = 10  # training steps between progress messages, unless a check is due

Batch = dict[str, torch.Tensor]


class TrainableModel(Protocol):
    """What the loop needs from a model: an `nn.Module` with a mean loss per batch."""

    def loss(self, batch: Batch) -> torch.Tensor:
        """Return the mean loss (e.g. posterior NLL) of a batch as a scalar tensor."""
        ...  # pragma: no cover


@dataclass(frozen=True)
class CoreBudget:
    """How the CPU cores are split between simulator workers and the trainer.

    Letting both sides use every core slows training a lot, so the split is
    explicit and recorded with every run.

    Attributes:
        sim_workers: DataLoader worker processes simulating data (0 = simulate in the trainer's
            own process, between steps).
        trainer_threads: torch intra-op threads for the trainer.
    """

    sim_workers: int
    trainer_threads: int

    def __post_init__(self) -> None:
        """Validate the split.

        Raises:
            ValueError: If sim_workers < 0 or trainer_threads < 1.
        """
        if self.sim_workers < 0 or self.trainer_threads < 1:
            raise ValueError(f"need sim_workers >= 0 and trainer_threads >= 1, got {self}")

    @classmethod
    def auto(cls, cores: int | None = None) -> "CoreBudget":
        """Default split of the usable cores (chosen from the throughput benchmark).

        With the default network the trainer, not simulation, is the bottleneck.

        Args:
            cores: Cores to split; defaults to the cores this process may use.

        Returns:
            Half the cores (at least one) for the trainer and a quarter for simulator workers
            (at least one when there are two or more cores; none on one core).
        """
        cores = cores or environment_info()["usable_cpus"] or 1
        trainer = max(1, cores // 2)
        workers = 0 if cores == 1 else max(1, cores // 4)
        return cls(sim_workers=workers, trainer_threads=trainer)

    def simulation_only(self) -> "CoreBudget":
        """The split for simulating with no trainer running (a fixed pool or held-out set).

        The trainer's threads would sit idle while a pool is simulated, so they become workers
        too; with the default split that is 7 workers on 10 cores instead of 2.

        Returns:
            As many workers as the budget's workers plus trainer threads, and one trainer
            thread; unchanged when the budget simulates in-process (no workers, e.g.
            `--sim-workers 0`, tests and single-core runs).
        """
        if self.sim_workers == 0:
            return self
        return CoreBudget(sim_workers=self.sim_workers + self.trainer_threads, trainer_threads=1)


@dataclass(frozen=True)
class TrainConfig:
    """Training settings.

    At least one of max_steps, max_seconds or max_simulations must be set, so a run always ends
    even if the validation loss keeps creeping down.

    Attributes:
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        grad_clip: Maximum gradient norm, > 0 (None = no clipping).
        eval_every: Steps between validation evaluations.
        patience: Evaluations without an improvement of at least min_delta before the plateau
            rule acts: it cuts the learning rate while cuts remain, else stops.
        min_delta: Smallest decrease in validation loss that counts as an improvement.
        lr_cuts: Learning-rate cuts before a plateau stops training (0: the first plateau stops
            it). Each cut multiplies the rate by lr_factor and restarts the patience count, so
            training settles instead of stopping on the noise of a constant rate.
        lr_factor: Factor applied to the learning rate at each cut.
        max_steps: Step budget.
        max_seconds: Wall-clock budget, including validation.
        max_simulations: Budget on training datasets drawn from the stream.
        target_val_loss: If set, the time to first reach it is recorded.
        prefetch_factor: Batches each worker keeps ready (bounds the queue).
        device: torch device for the trainer ("cpu", "cuda", "mps").
        seed: Seed for weight initialisation.
    """

    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float | None = 1.0
    eval_every: int = 100
    patience: int = 5
    min_delta: float = 1e-3
    lr_cuts: int = 3
    lr_factor: float = 0.5
    max_steps: int | None = None
    max_seconds: float | None = 3600.0
    max_simulations: int | None = None
    target_val_loss: float | None = None
    prefetch_factor: int = 4
    device: str = "cpu"
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate the settings.

        Raises:
            ValueError: If no budget is set or a setting is out of range.
        """
        if self.max_steps is None and self.max_seconds is None and self.max_simulations is None:
            raise ValueError("set at least one of max_steps, max_seconds or max_simulations")
        if self.eval_every < 1 or self.patience < 1 or self.prefetch_factor < 1:
            raise ValueError("eval_every, patience and prefetch_factor must be >= 1")
        if self.lr_cuts < 0 or not 0 < self.lr_factor < 1:
            raise ValueError("lr_cuts must be >= 0 and lr_factor in (0, 1)")
        if self.grad_clip is not None and self.grad_clip <= 0:
            # clip_grad_norm_ with a negative norm flips the gradient (gradient ascent).
            raise ValueError("grad_clip must be > 0 (None: no clipping)")


@dataclass
class TrainResult:
    """Outcome of a training run.

    Attributes:
        history: One row per evaluation: step, simulations, elapsed_s, train_loss, val_loss,
            lr (the learning rate the steps since the previous row used) and grad_norm (their
            mean gradient norm before clipping).
            train_loss is the mean over the steps since the previous row, so a final row
            written after a budget stop may average fewer than eval_every steps.
        best_val_loss: Lowest validation loss (its weights are loaded into the model).
        best_step: Step at which it was reached.
        stop_reason: "plateau", "max_steps", "max_seconds", "max_simulations" or "exhausted".
        steps: Optimiser steps taken.
        simulations: Training datasets consumed.
        startup_s: Wait for the first batch (worker start-up plus the first simulations).
        data_wait_s: Time blocked waiting for later batches (queue starvation).
        compute_s: Time in forward/backward/optimiser steps.
        time_to_target_s: Elapsed time when target_val_loss was first reached, if it was.
        budget: The core split used.
        timing: Wall/CPU time of the whole run.
        replay_from_step: With a simulation cap, the step from which training replayed the
            capped simulations (None if it never reached the cap).
    """

    history: pd.DataFrame
    best_val_loss: float
    best_step: int
    stop_reason: str
    steps: int
    simulations: int
    startup_s: float
    data_wait_s: float
    compute_s: float
    time_to_target_s: float | None
    budget: CoreBudget
    timing: TimingRecord = field(default_factory=lambda: TimingRecord("train"))
    replay_from_step: int | None = None

    @property
    def starvation(self) -> float:
        """Fraction of the training time (after start-up) spent waiting for data."""
        busy = self.data_wait_s + self.compute_s
        return self.data_wait_s / busy if busy > 0 else 0.0

    @property
    def steps_per_s(self) -> float:
        """Optimiser steps per second, after start-up."""
        busy = self.data_wait_s + self.compute_s
        return self.steps / busy if busy > 0 else 0.0

    @property
    def simulations_per_s(self) -> float:
        """Training datasets consumed per second, after start-up."""
        busy = self.data_wait_s + self.compute_s
        return self.simulations / busy if busy > 0 else 0.0

    def summary(self) -> dict[str, Any]:
        """Flat summary for results tables and logging.

        Returns:
            Scalars describing the run, including the core budget and throughput.
        """
        return {
            "best_val_loss": self.best_val_loss,
            "best_step": self.best_step,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "simulations": self.simulations,
            "startup_s": self.startup_s,
            "data_wait_s": self.data_wait_s,
            "compute_s": self.compute_s,
            "starvation": self.starvation,
            "steps_per_s": self.steps_per_s,
            "simulations_per_s": self.simulations_per_s,
            "time_to_target_s": self.time_to_target_s,
            "wall_s": self.timing.wall_s,
            "replay_from_step": self.replay_from_step,
            **asdict(self.budget),
        }


def _limit_worker_threads(_worker_id: int) -> None:
    """Keep each simulator worker to one torch thread, so workers don't fight the trainer.

    Args:
        _worker_id: DataLoader worker id (unused).
    """
    torch.set_num_threads(1)


def make_loader(stream: BatchStream, budget: CoreBudget, prefetch_factor: int = 4) -> DataLoader:
    """Wrap a stream in a DataLoader with `budget.sim_workers` worker processes.

    Workers start with "spawn" on every platform: forking a process that already runs torch
    threads can deadlock, and spawn behaves the same on Linux and macOS.

    Args:
        stream: Batch stream (yields whole batches, so no DataLoader batching).
        budget: Core split.
        prefetch_factor: Batches each worker keeps ready.

    Returns:
        The DataLoader.
    """
    if budget.sim_workers == 0:
        return DataLoader(stream, batch_size=None)
    return DataLoader(
        stream,
        batch_size=None,
        num_workers=budget.sim_workers,
        prefetch_factor=prefetch_factor,
        worker_init_fn=_limit_worker_threads,
        multiprocessing_context=multiprocessing.get_context("spawn"),
    )


@contextlib.contextmanager
def iterate_batches(
    stream: BatchStream, budget: CoreBudget, prefetch_factor: int = 4
) -> Iterator[Iterator[Batch]]:
    """Iterate over a stream's batches, stopping the worker processes promptly afterwards.

    On shutdown torch joins each worker with a 5 s timeout. Here (torch 2.16, Python 3.14,
    macOS) that join always ran to its timeout although the worker had already exited: join waits
    on the process's sentinel pipe, which did not signal, while polling the exit status sees the
    exit at once. That added 5 s per worker to every run. So the workers are terminated (they
    hold nothing worth keeping once we stop reading) and reaped by polling.

    Torch's own shutdown must then not run at all: its first step sets the workers' done event,
    whose lock a worker takes on every check of the event, so a worker killed while holding it
    leaves that `set()` blocked forever at 0% CPU (torch's comments name this "hanging in
    `Event.set()`"), when the iterator is released. So the iterator is marked
    shut down here and its index queues closed, which is all torch's shutdown has left to do.

    Args:
        stream: Batch stream.
        budget: Core split.
        prefetch_factor: Batches each worker keeps ready.

    Yields:
        An iterator over the batches, in order.
    """
    iterator = None
    try:
        with _interrupts_held():  # or the workers would be left to torch's shutdown
            iterator = iter(make_loader(stream, budget, prefetch_factor))
        yield iterator
    finally:
        try:
            with _interrupts_held():  # a second one would leave this half done
                _stop_workers(iterator)
        except BaseException:  # one that came with the first, before it could be put off
            _stop_workers(iterator)  # does nothing if that was done
            raise


def _stop_workers(iterator: Iterator[Batch] | None) -> None:
    """End a DataLoader iterator's workers and shut it down, as `iterate_batches` describes.

    Args:
        iterator: The iterator, or None if it was never made.
    """
    # `_workers` is private DataLoader state; without it, torch's own (slow) shutdown runs.
    workers = getattr(iterator, "_workers", [])
    if getattr(iterator, "_worker_pids_set", False):
        # Stop torch's SIGCHLD handler from watching these workers first, as torch's own
        # shutdown does; otherwise a terminated worker can raise "killed by signal" here.
        try:
            signal_handling._remove_worker_pids(id(iterator))
            iterator._worker_pids_set = False
        except AttributeError:  # private torch API changed: fall back to torch's shutdown
            logger.warning("Cannot deregister DataLoader workers; using torch's slow shutdown")
            workers = []
    for stop in ("terminate", "kill"):  # SIGKILL only for a worker that ignored SIGTERM
        for worker in workers:
            if worker.is_alive():
                getattr(worker, stop)()
        deadline = time.monotonic() + WORKER_EXIT_TIMEOUT_S
        # is_alive() polls the exit status (waitpid), which records it for torch's join.
        while any(worker.is_alive() for worker in workers) and time.monotonic() < deadline:
            time.sleep(0.01)
    if workers:
        _skip_torch_shutdown(iterator)


def _skip_torch_shutdown(iterator: Iterator[Batch]) -> None:
    """Finish a DataLoader iterator whose workers are gone without torch's own shutdown.

    See `iterate_batches` for why torch's shutdown would hang. With the workers reaped, what it
    has left to do is close the index queues; the queues' feeder threads are told not to wait
    for the (dead) readers.

    Closing a queue takes its lock, which an interrupt can leave locked for good: Python raises
    KeyboardInterrupt between any two steps, also just before the lock is released. So the queues
    are closed in a thread that is not waited for when it gets stuck.

    Args:
        iterator: A multi-worker DataLoader iterator whose workers have all exited.
    """
    # Private torch state: makes `_shutdown_workers` (and so `__del__`) a no-op.
    iterator._shutdown = True
    queues = getattr(iterator, "_index_queues", [])
    for queue in queues:
        queue.cancel_join_thread()
    closing = threading.Thread(target=lambda: [queue.close() for queue in queues], daemon=True)
    closing.start()
    closing.join(timeout=QUEUE_CLOSE_TIMEOUT_S)


@contextlib.contextmanager
def _interrupts_held() -> Iterator[None]:
    """Put off Ctrl-C, and other signals that Python handles, to the end of a short step.

    Only the main thread gets them, and may change what they do; in another this does nothing.

    Yields:
        None.
    """
    came: list[int] = []
    handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        numbers = [getattr(signal, name, None) for name in ("SIGINT", "SIGTERM", "SIGHUP")]
        # Windows has no SIGHUP.
        usual = {number: signal.getsignal(number) for number in numbers if number is not None}
        handlers = {number: handler for number, handler in usual.items() if callable(handler)}
    holding = True

    def hold(number: int, frame: FrameType | None) -> None:
        # Once done, one that is still in place, because another signal came before it was taken
        # away, does what was there before it.
        if holding:
            came.append(number)
        else:
            handlers[number](number, frame)

    try:
        for number in handlers:
            signal.signal(number, hold)
        yield
    finally:
        holding = False
        for number, handler in handlers.items():
            signal.signal(number, handler)
        for number in came[:1]:
            handlers[number](number, None)


def materialize(
    stream: BatchStream, budget: CoreBudget | None = None, data: str | None = None
) -> list[Batch]:
    """Make every batch of a finite stream, e.g. a fixed validation set, in parallel.

    Args:
        stream: A stream with a finite `n_batches`.
        budget: Core split; its simulator workers make the batches. Defaults to
            `CoreBudget.auto()`.
        data: Which datasets these are, for progress: "validation", "calibration" or
            "training". None says nothing about them.

    Returns:
        The batches from `stream.start` to `n_batches`, in order.

    Raises:
        ValueError: If the stream is endless.
    """
    if stream.n_batches is None:
        raise ValueError("cannot materialize an endless stream; set n_batches")
    budget = budget or CoreBudget.auto()
    count = stream.n_batches - stream.start
    with timed("materialize", n_batches=count), iterate_batches(stream, budget) as it:
        # Take exactly the remaining batches rather than running to StopIteration, which would
        # start torch's slow worker shutdown before `iterate_batches` can step in.
        total = getattr(stream, "total", stream.n_batches)  # a pool is simulated in several parts
        batches = []
        for index in range(stream.start, stream.n_batches):
            batches.append(next(it))
            if data:
                logger.debug("Simulated %s batch %d of %d", data, index + 1, total)
        return batches


def _to_device(batch: Batch, device: torch.device) -> Batch:
    """Move every tensor of a batch to the device.

    Args:
        batch: Batch of tensors.
        device: Target device.

    Returns:
        The batch on the device.
    """
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def evaluate(model: nn.Module, batches: list[Batch], device: torch.device) -> float:
    """Mean loss over fixed validation batches, weighted by batch size.

    Args:
        model: Model with a `loss(batch)` method.
        batches: Validation batches.
        device: Device the model is on.

    Returns:
        The mean loss per dataset.
    """
    model.eval()
    total = count = 0.0
    for batch in batches:
        n = len(batch["target"])
        total += float(model.loss(_to_device(batch, device))) * n
        count += n
    model.train()
    return total / count


def train(
    model: nn.Module,
    stream: BatchStream,
    validation: list[Batch],
    config: TrainConfig,
    budget: CoreBudget | None = None,
    checkpoint: str | Path | None = None,
    replay: Callable[[list[Batch] | None], BatchStream] | None = None,
) -> TrainResult:
    """Train `model` on batches from `stream` until a stopping rule fires.

    With `replay` (a simulation cap, `fit_design(simulation_cap=...)`), `stream` is the finite
    fresh stream up to the cap; if training has not stopped when it runs out, it goes on with
    `replay(kept)`, a stream replaying the batches drawn so far (or `replay(None)` when they are
    not all in memory, after a resume), in the trainer's process.

    With a checkpoint path, the run's whole state is saved there at every evaluation, and a
    run that finds one continues from it: the same weights, optimiser, best-so-far, counters,
    history and torch random state, with the stream resumed at the next batch, so an
    interrupted run ends as an uninterrupted one would. Budgets and the result's startup, data
    wait and compute times count the whole run (before the interruption included); its
    `timing` (wall and CPU time) covers this session only.

    Args:
        model: Model with a `loss(batch) -> scalar tensor` method (see `TrainableModel`).
        stream: Training batches (`SimulationStream` or `CachedStream`).
        validation: Fixed validation batches from the same design.
        config: Training settings.
        budget: Core split; defaults to `CoreBudget.auto()`.
        checkpoint: File to save the run's state to and resume from; None for no checkpoints.
            The caller removes it once the result is safely kept.
        replay: Builds the replay stream once the fresh stream runs out (see above); None to
            stop there ("exhausted").

    Returns:
        The result; the model is left holding the weights with the best validation loss.

    Raises:
        ValueError: If there are no validation batches, or `replay` is given with an endless
            stream.
    """
    if not validation:
        raise ValueError("need at least one validation batch")
    if replay is not None and stream.n_batches is None:
        raise ValueError("replay needs a finite stream (the batches up to the cap)")
    if isinstance(stream, SimulationStream) and stream.seed == VALIDATION_SEED:
        logger.warning(
            "Training stream uses VALIDATION_SEED %d, so it trains on the validation datasets",
            VALIDATION_SEED,
        )
    budget = budget or CoreBudget.auto()
    torch.manual_seed(config.seed)
    torch.set_num_threads(budget.trainer_threads)
    device = torch.device(config.device)
    model.to(device).train()
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    logger.info(
        "Training %s: %d simulator workers, %d trainer threads, device %s",
        type(model).__name__,
        budget.sim_workers,
        budget.trainer_threads,
        device,
    )

    with (
        timed("train", model=type(model).__name__, **asdict(budget)) as timing,
        contextlib.ExitStack() as stack,
    ):
        start = time.perf_counter()
        history: list[dict[str, float]] = []
        best_loss, best_step, best_state = math.inf, 0, copy.deepcopy(model.state_dict())
        steps = simulations = evals_since_best = cuts = 0
        startup = data_wait = compute = 0.0
        time_to_target = None
        losses: list[float] = []
        norms: list[float] = []  # gradient norms before clipping, since the last history row
        stop_reason = None
        state = None
        # Batches of the fresh stream, kept for replay; None once they can't all be kept.
        kept: list[Batch] | None = [] if replay is not None else None
        replay_from = None
        budget_now = budget  # the loader's core split: no simulator workers while replaying
        fresh_batches = stream.n_batches  # with replay: the batches up to the cap
        if checkpoint is not None and (state := _read_checkpoint(checkpoint)) is not None:
            try:
                model.load_state_dict(state["model"])
                optimiser.load_state_dict(state["optimiser"])
            except (RuntimeError, ValueError, KeyError) as error:
                raise RuntimeError(f"checkpoint {checkpoint} does not fit this model ({error}); "
                                   "delete it to train from the start") from error  # fmt: skip
            best_state = state["best_state"]
            history = state["history"]
            best_loss, best_step = state["best_loss"], state["best_step"]
            steps, simulations = state["steps"], state["simulations"]
            evals_since_best = state["evals_since_best"]
            # Absent from checkpoints written before the cuts existed (no cuts then).
            cuts = state.get("cuts", 0)
            startup, data_wait, compute = state["startup"], state["data_wait"], state["compute"]
            time_to_target = state["time_to_target"]
            start -= state["elapsed"]  # budgets count the time before the interruption
            stream = copy.copy(stream)  # leave the caller's stream at its own start
            stream.start = steps
            kept = None  # the batches before the interruption are gone from memory
            logger.warning("Resuming training from %s at step %d (%.0f s in)", checkpoint,
                           steps, state["elapsed"])  # fmt: skip
            if evals_since_best >= config.patience and cuts >= config.lr_cuts:
                stop_reason = "plateau"
            stop_reason = stop_reason or _budget_spent(
                config, steps, simulations, time.perf_counter() - start
            )
            if replay is not None and steps > stream.n_batches:
                # Interrupted while replaying: replay again, from where it was. (Exactly at
                # the cap, the loop switches as an uninterrupted run did, after the random
                # state is restored.)
                replay_from = stream.n_batches
                if stop_reason is None:
                    stream = replay(None)
                    stream.start = steps - replay_from
                    budget_now = CoreBudget(sim_workers=0,
                                            trainer_threads=budget.trainer_threads)  # fmt: skip
        # Created before the random state is restored: the loader draws its base seed from the
        # torch generator, which an uninterrupted run did at this point too, before any step.
        batches = stack.enter_context(iterate_batches(stream, budget_now, config.prefetch_factor))
        if state is not None:
            torch.set_rng_state(state["torch_rng"])

        while stop_reason is None:
            if replay is not None and replay_from is None and steps >= fresh_batches:
                # The cap is reached: stop simulating and replay what was drawn. Switched
                # before the fresh stream runs out: running a loader to its end starts torch's
                # own worker shutdown, which `iterate_batches` exists to avoid. Outside the
                # data-wait timing: saving and gathering the pool is not waiting on simulation.
                stack.close()
                replay_from = steps
                logger.info("Simulation cap reached at step %d (%d simulations): replaying them",
                            steps, simulations)  # fmt: skip
                stream = replay(kept)
                kept = None
                serial = CoreBudget(sim_workers=0, trainer_threads=budget.trainer_threads)
                batches = stack.enter_context(
                    iterate_batches(stream, serial, config.prefetch_factor)
                )
            fetch_start = time.perf_counter()
            batch = next(batches, None)
            if batch is None:
                stop_reason = "exhausted"
                break
            if kept is not None:
                # Copied out of the loader's shared memory, so many kept batches don't hold
                # many shared-memory handles.
                kept.append({key: value.clone() for key, value in batch.items()})
                if len(kept) == 1:
                    # Every drawn batch stays in memory until the cap (and the pool briefly
                    # twice at the switch): say how much a large cap will take.
                    size = sum(value.nbytes for value in batch.values())
                    logger.info("Keeping up to %d batches for replay: about %.2f GB in memory",
                                fresh_batches, size * fresh_batches / 1e9)  # fmt: skip
            if steps == 0:
                startup = time.perf_counter() - fetch_start
            else:
                data_wait += time.perf_counter() - fetch_start

            step_start = time.perf_counter()
            loss = model.loss(_to_device(batch, device))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            # Clipping at infinity measures the norm without changing it, so the history shows
            # how often and how hard a finite clip acts.
            clip = math.inf if config.grad_clip is None else config.grad_clip
            norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), clip)))
            optimiser.step()
            losses.append(loss.item())
            compute += time.perf_counter() - step_start
            steps += 1
            simulations += len(batch["target"])
            if steps % PROGRESS_EVERY_STEPS == 0 and steps % config.eval_every != 0:
                logger.debug("Training step %d: %.1f s", steps, time.perf_counter() - start)

            if steps % config.eval_every == 0:
                val_loss = evaluate(model, validation, device)
                elapsed = time.perf_counter() - start
                history.append(
                    {
                        "step": steps,
                        "simulations": simulations,
                        "elapsed_s": elapsed,
                        "train_loss": sum(losses) / len(losses),
                        "val_loss": val_loss,
                        "lr": optimiser.param_groups[0]["lr"],
                        "grad_norm": sum(norms) / len(norms),
                    }
                )
                losses, norms = [], []
                logger.info("Step %d: val loss %.4f (%.1f s)", steps, val_loss, elapsed)
                time_to_target = time_to_target or _target_time(config, val_loss, elapsed)
                if val_loss < best_loss - config.min_delta:
                    best_loss, best_step, evals_since_best = val_loss, steps, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    evals_since_best += 1
                    if evals_since_best >= config.patience:
                        if cuts < config.lr_cuts:
                            cuts += 1
                            evals_since_best = 0
                            for group in optimiser.param_groups:
                                group["lr"] *= config.lr_factor
                            logger.info(
                                "Plateau at step %d: learning rate cut to %.2e (cut %d of %d)",
                                steps, optimiser.param_groups[0]["lr"], cuts, config.lr_cuts,
                            )  # fmt: skip
                        else:
                            stop_reason = "plateau"
                if checkpoint is not None:
                    _save_checkpoint(checkpoint, {
                        "model": model.state_dict(), "optimiser": optimiser.state_dict(),
                        "torch_rng": torch.get_rng_state(), "best_state": best_state,
                        "history": history, "best_loss": best_loss, "best_step": best_step,
                        "steps": steps, "simulations": simulations,
                        "evals_since_best": evals_since_best, "cuts": cuts, "startup": startup,
                        "data_wait": data_wait, "compute": compute,
                        "time_to_target": time_to_target, "elapsed": elapsed,
                    })  # fmt: skip
            stop_reason = stop_reason or _budget_spent(
                config, steps, simulations, time.perf_counter() - start
            )

        stack.close()  # stop the simulator workers before the final evaluation

        # A run can end between evaluations; score the final weights so they can win too.
        if not history or history[-1]["step"] != steps:
            val_loss = evaluate(model, validation, device)
            elapsed = time.perf_counter() - start
            time_to_target = time_to_target or _target_time(config, val_loss, elapsed)
            history.append(
                {
                    "step": steps,
                    "simulations": simulations,
                    "elapsed_s": elapsed,
                    "train_loss": sum(losses) / len(losses) if losses else math.nan,
                    "val_loss": val_loss,
                    "lr": optimiser.param_groups[0]["lr"],
                    "grad_norm": sum(norms) / len(norms) if norms else math.nan,
                }
            )
            # No min_delta here: min_delta only decides when to stop, and the run has already
            # stopped, so the final weights win whenever they are strictly better.
            if val_loss < best_loss:
                best_loss, best_step, best_state = (
                    val_loss,
                    steps,
                    copy.deepcopy(model.state_dict()),
                )
        model.load_state_dict(best_state)

    logger.info(
        "Training stopped (%s) after %d steps, %d simulations, %.1f s; best val loss %.4f at "
        "step %d",
        stop_reason,
        steps,
        simulations,
        timing.wall_s,
        best_loss,
        best_step,
    )
    return TrainResult(
        history=pd.DataFrame(history),
        best_val_loss=best_loss,
        best_step=best_step,
        stop_reason=stop_reason,
        steps=steps,
        simulations=simulations,
        startup_s=startup,
        data_wait_s=data_wait,
        compute_s=compute,
        time_to_target_s=time_to_target,
        budget=budget,
        timing=timing,
        replay_from_step=replay_from,
    )


def _read_checkpoint(path: str | Path) -> dict[str, Any] | None:
    """Read a training checkpoint.

    Args:
        path: Checkpoint file.

    Returns:
        What `_save_checkpoint` was given; None if there is no file, or it is damaged.
    """
    if not Path(path).exists():
        return None
    try:
        # To the CPU: the torch random state must stay there (set_rng_state refuses a GPU
        # tensor), and load_state_dict moves weights and optimiser state as needed.
        return read_torch(path, map_location="cpu", weights_only=True)
    except DamagedFileError as error:  # not any other: training would replace a good checkpoint
        logger.warning("Checkpoint %s is unreadable (%s); training from the start", path, error)
        return None


def _save_checkpoint(path: str | Path, state: dict[str, Any]) -> None:
    """Write a training checkpoint atomically.

    `save_torch` writes it under a temporary name and moves it into place, so an interruption
    mid-write never leaves a truncated checkpoint to resume from.

    Args:
        path: Checkpoint file.
        state: Everything `train` needs to resume.
    """
    save_torch(state, path)


def _target_time(config: TrainConfig, val_loss: float, elapsed: float) -> float | None:
    """Elapsed time if this evaluation reaches the target validation loss.

    Args:
        config: Training settings with the optional target.
        val_loss: Validation loss of this evaluation.
        elapsed: Seconds since the run started.

    Returns:
        `elapsed` if a target is set and reached, else None.
    """
    if config.target_val_loss is not None and val_loss <= config.target_val_loss:
        return elapsed
    return None


def _budget_spent(config: TrainConfig, steps: int, simulations: int, elapsed: float) -> str | None:
    """Name the first exhausted budget, if any.

    Args:
        config: Training settings with the budgets.
        steps: Steps taken.
        simulations: Datasets consumed.
        elapsed: Seconds since the run started.

    Returns:
        "max_steps", "max_simulations" or "max_seconds", or None if all budgets remain.
    """
    if config.max_steps is not None and steps >= config.max_steps:
        return "max_steps"
    if config.max_simulations is not None and simulations >= config.max_simulations:
        return "max_simulations"
    if config.max_seconds is not None and elapsed >= config.max_seconds:
        return "max_seconds"
    return None
