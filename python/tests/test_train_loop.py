"""Tests for the training loop: stopping rules, best-weight restore, core budget, timings."""

import math
import time

import pytest
import torch

from neuralne.design import SamplingDesign
from neuralne.simulate import simulate_batch
from neuralne.train import (
    VALIDATION_SEED,
    CachedStream,
    CoreBudget,
    SimulationStream,
    TrainConfig,
    TrainResult,
    evaluate,
    materialize,
    train,
)
from neuralne.train.data import PoolStream
from neuralne.train.loop import _limit_worker_threads, iterate_batches
from neuralne.train.toy import ToyPosterior

ONE = SamplingDesign.one_sample(20, 40)
SERIAL = CoreBudget(sim_workers=0, trainer_threads=1)


@pytest.fixture(scope="module")
def validation():
    """A small fixed validation set from its own seed."""
    return materialize(SimulationStream(ONE, seed=999, batch_size=32, n_batches=2), SERIAL)


def run(validation, budget=SERIAL, stream=None, **config):
    """Train a fresh toy model briefly (eval every 5 steps unless overridden)."""
    model = ToyPosterior(n_samples=1)
    config = {"eval_every": 5, "lr": 1e-2, **config}
    stream = stream or SimulationStream(ONE, seed=0, batch_size=16)
    return model, train(model, stream, validation, TrainConfig(**config), budget)


def test_training_reduces_validation_loss_and_restores_best_weights(validation):
    """Training beats the untrained model and leaves the best weights loaded."""
    torch.manual_seed(15)  # a run that gets worse after its best step, so restoring shows
    untrained = evaluate(ToyPosterior(n_samples=1), validation, torch.device("cpu"))
    torch.manual_seed(15)
    # min_delta=0: by default a smaller gain than min_delta does not count as a new best.
    model, result = run(validation, max_steps=40, min_delta=0)
    assert result.best_step < result.steps
    assert result.stop_reason == "max_steps"
    assert result.steps == 40
    assert result.simulations == 40 * 16
    assert result.best_val_loss < untrained
    assert result.best_val_loss == min(result.history["val_loss"])
    assert evaluate(model, validation, torch.device("cpu")) == pytest.approx(result.best_val_loss)


def test_history_has_one_row_per_evaluation(validation):
    """History rows come every eval_every steps, plus one for the final weights."""
    _, result = run(validation, max_steps=12)
    # Evaluations at steps 5 and 10, plus the final weights at step 12.
    assert result.history["step"].tolist() == [5, 10, 12]
    assert list(result.history.columns) == [
        "step",
        "simulations",
        "elapsed_s",
        "train_loss",
        "val_loss",
        "lr",
        "grad_norm",
    ]
    # The final row, after the budget stop, has the rate and norm of its steps too.
    assert result.history["lr"].iloc[-1] == pytest.approx(1e-2)
    assert result.history["grad_norm"].notna().all()


def test_gradient_norm_is_recorded_before_clipping(validation):
    """The recorded norm is the unclipped one, so it can exceed the clip."""
    _, clipped = run(validation, max_steps=10, grad_clip=1e-6)
    _, free = run(validation, max_steps=10, grad_clip=None)
    assert (clipped.history["grad_norm"] > 1e-6).all()
    assert free.history["grad_norm"].notna().all()


def test_stops_on_plateau(validation):
    """Training stops once patience evaluations pass without improvement."""
    # An improvement of 100 nats is impossible, so patience runs out after two evaluations.
    _, result = run(validation, max_steps=1000, patience=2, min_delta=100.0, lr_cuts=0)
    assert result.stop_reason == "plateau"
    assert result.steps == 15  # first evaluation sets the best, the next two don't beat it


def test_plateau_cuts_the_learning_rate_before_stopping(validation):
    """Each plateau halves the rate and restarts patience until the cuts run out."""
    _, result = run(validation, max_steps=1000, patience=2, min_delta=100.0, lr_cuts=2)
    assert result.stop_reason == "plateau"
    # Best at step 5; plateaus at 15 and 25 cut the rate; the one at 35 stops.
    assert result.steps == 35
    # Each row holds the rate its steps used.
    assert result.history["lr"].tolist() == pytest.approx(
        [1e-2, 1e-2, 1e-2, 5e-3, 5e-3, 2.5e-3, 2.5e-3]
    )


def test_learning_rate_cut_by_lr_factor(validation):
    """The cut multiplies the rate by lr_factor."""
    _, result = run(validation, max_steps=1000, patience=1, min_delta=100.0, lr_cuts=1,
                    lr_factor=0.1)  # fmt: skip
    assert result.history["lr"].tolist() == pytest.approx([1e-2, 1e-2, 1e-3])


def test_run_resumed_after_a_cut_ends_as_uninterrupted(validation, tmp_path):
    """The cut count and the cut rate come back from the checkpoint."""
    config = {"eval_every": 5, "lr": 1e-2, "seed": 7, "patience": 2, "min_delta": 100.0,
              "lr_cuts": 2}  # fmt: skip
    stream = SimulationStream(ONE, seed=0, batch_size=16)
    torch.manual_seed(0)
    whole = train(ToyPosterior(n_samples=1), stream, validation,
                  TrainConfig(max_steps=1000, **config), SERIAL)  # fmt: skip
    checkpoint = tmp_path / "run.pt"
    torch.manual_seed(0)
    first = train(ToyPosterior(n_samples=1), stream, validation,
                  TrainConfig(max_steps=20, **config), SERIAL, checkpoint)  # fmt: skip
    assert first.history["lr"].iloc[-1] == pytest.approx(5e-3)  # one cut made
    resumed = train(ToyPosterior(n_samples=1), stream, validation,
                    TrainConfig(max_steps=1000, **config), SERIAL, checkpoint)  # fmt: skip
    assert resumed.steps == whole.steps == 35 and resumed.stop_reason == "plateau"
    assert resumed.history["lr"].tolist() == whole.history["lr"].tolist()
    assert resumed.history["val_loss"].tolist() == whole.history["val_loss"].tolist()


def test_stops_on_simulation_budget(validation):
    """Training stops on the first batch that reaches the simulation budget."""
    _, result = run(validation, max_simulations=50, max_seconds=None)
    assert result.stop_reason == "max_simulations"
    assert result.simulations == 64  # four batches of 16 reach the budget of 50


def test_stops_on_wall_clock_budget(validation):
    """A zero wall-clock budget stops after the first step."""
    _, result = run(validation, max_seconds=0.0)
    assert result.stop_reason == "max_seconds"
    assert result.steps == 1


def test_finite_stream_ends_training(validation):
    """Running out of data ends training with reason 'exhausted'."""
    stream = SimulationStream(ONE, seed=1, batch_size=16, n_batches=3)
    _, result = run(validation, stream=stream, max_steps=100)
    assert result.stop_reason == "exhausted"
    assert result.steps == 3
    assert not math.isnan(result.history["train_loss"].iloc[-1])


def test_trains_from_cache(validation):
    """Cache mode trains through the same loop and stops after its epochs."""
    cache = simulate_batch(ONE, 32, seed=2).datasets
    stream = CachedStream(cache, ONE, seed=0, batch_size=16, n_epochs=2)
    _, result = run(validation, stream=stream, max_steps=100)
    assert result.stop_reason == "exhausted"
    assert result.simulations == 64


def test_records_time_to_target(validation):
    """Time to target is the first evaluation reaching it, else None."""
    _, reached = run(validation, max_steps=10, target_val_loss=1e6)
    assert reached.time_to_target_s == pytest.approx(reached.history["elapsed_s"].iloc[0])
    _, missed = run(validation, max_steps=10, target_val_loss=-1e6)
    assert missed.time_to_target_s is None


def test_summary_reports_budget_and_throughput(validation):
    """The summary carries the core split and consistent throughput figures."""
    _, result = run(validation, max_steps=10)
    summary = result.summary()
    assert summary["sim_workers"] == 0
    assert summary["trainer_threads"] == 1
    assert summary["steps_per_s"] > 0
    assert summary["simulations_per_s"] == pytest.approx(16 * summary["steps_per_s"])
    assert 0 <= summary["starvation"] <= 1
    assert summary["wall_s"] > 0


def test_throughput_is_zero_before_any_step():
    """Throughput properties avoid dividing by zero for an empty run."""
    empty = TrainResult(
        history=None,
        best_val_loss=math.inf,
        best_step=0,
        stop_reason="exhausted",
        steps=0,
        simulations=0,
        startup_s=0.0,
        data_wait_s=0.0,
        compute_s=0.0,
        time_to_target_s=None,
        budget=SERIAL,
    )
    assert empty.starvation == empty.steps_per_s == empty.simulations_per_s == 0.0


def test_trains_with_parallel_simulator_workers(validation):
    """Training with two spawned simulator workers runs and shuts down promptly."""
    start = time.perf_counter()
    _, result = run(validation, budget=CoreBudget(sim_workers=2, trainer_threads=1), max_steps=10)
    assert result.steps == 10
    assert result.startup_s > 0
    # Regression: torch's shutdown used to add 5 s per worker (see iterate_batches).
    assert time.perf_counter() - start < 8


def test_worker_shutdown_is_prompt():
    """Leaving iterate_batches stops the workers in well under torch's 5 s join timeout."""
    stream = SimulationStream(ONE, seed=3, batch_size=4)
    with iterate_batches(stream, CoreBudget(sim_workers=2, trainer_threads=1)) as batches:
        next(batches)
        stop = time.perf_counter()
    del batches  # torch's own worker shutdown runs when the last reference goes
    # Regression: torch's own join waited 5 s per worker; reaping by polling takes milliseconds.
    assert time.perf_counter() - stop < 2


def test_shutdown_survives_a_worker_killed_holding_the_done_event_lock():
    """Regression: shutdown must not block on a dead lock.

    A worker killed while holding the done event's lock left the parent blocked in torch's
    `Event.set()` when the iterator was released. The test holds that lock itself, as the
    killed worker would, and releases it at the end so a failure cannot hang the suite.
    """
    import gc
    import threading

    stream = SimulationStream(ONE, seed=6, batch_size=4)
    with iterate_batches(stream, CoreBudget(sim_workers=2, trainer_threads=1)) as batches:
        next(batches)
        lock = batches._workers_done_event._cond  # a Condition over a non-recursive Lock
        lock.acquire()
    try:

        def release_iterator() -> None:
            """Drop the last reference, which runs torch's shutdown if it was not skipped."""
            nonlocal batches
            del batches
            gc.collect()

        thread = threading.Thread(target=release_iterator, daemon=True)
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive(), "shutdown blocked on the done event's lock"
    finally:
        lock.release()


def test_train_needs_validation_data():
    """Training without validation batches is refused."""
    with pytest.raises(ValueError, match="validation"):
        train(ToyPosterior(1), SimulationStream(ONE, 0, 4), [], TrainConfig(max_steps=1), SERIAL)


def test_materialize_rejects_endless_stream():
    """Only finite streams can be materialized."""
    with pytest.raises(ValueError, match="endless"):
        materialize(SimulationStream(ONE, 0, 4), SERIAL)


def test_config_requires_a_budget():
    """A config with no step, time or simulation budget is refused."""
    with pytest.raises(ValueError, match="at least one"):
        TrainConfig(max_seconds=None)


@pytest.mark.parametrize("field", ["eval_every", "patience", "prefetch_factor"])
def test_config_rejects_non_positive_settings(field):
    """Evaluation interval, patience and prefetch must be positive."""
    with pytest.raises(ValueError, match=">= 1"):
        TrainConfig(**{field: 0})


@pytest.mark.parametrize("settings", [{"lr_cuts": -1}, {"lr_factor": 1.0}, {"lr_factor": 0.0}])
def test_config_rejects_bad_learning_rate_cuts(settings):
    """Cuts must be non-negative and the factor strictly between 0 and 1."""
    with pytest.raises(ValueError, match="lr_cuts"):
        TrainConfig(**settings)


@pytest.mark.parametrize("grad_clip", [0.0, -1.0])
def test_config_rejects_a_non_positive_gradient_clip(grad_clip):
    """A negative clip would flip the gradient; None, not 0, turns clipping off."""
    with pytest.raises(ValueError, match="grad_clip"):
        TrainConfig(grad_clip=grad_clip)


def test_core_budget_validation():
    """Negative workers or zero trainer threads are refused."""
    with pytest.raises(ValueError):
        CoreBudget(sim_workers=-1, trainer_threads=1)
    with pytest.raises(ValueError):
        CoreBudget(sim_workers=1, trainer_threads=0)


@pytest.mark.parametrize(
    ("cores", "workers", "threads"), [(1, 0, 1), (2, 1, 1), (4, 1, 2), (10, 2, 5), (16, 4, 8)]
)
def test_core_budget_auto_split(cores, workers, threads):
    """auto() gives half the cores to the trainer and a quarter to simulator workers."""
    assert CoreBudget.auto(cores) == CoreBudget(sim_workers=workers, trainer_threads=threads)


@pytest.mark.parametrize(
    ("budget", "expected"),
    [((2, 5), (7, 1)), ((1, 1), (2, 1)), ((0, 1), (0, 1)), ((0, 4), (0, 4))],
)
def test_core_budget_simulation_only(budget, expected):
    """With no trainer running, its threads become workers; in-process budgets are kept.

    Regression: pools were simulated on the training split (2 workers of 10 cores), so a
    large linked pool took hours.
    """
    assert CoreBudget(*budget).simulation_only() == CoreBudget(*expected)


def test_core_budget_auto_uses_usable_cpus():
    """auto() without a core count uses the cores this process may use."""
    budget = CoreBudget.auto()
    assert budget.sim_workers + budget.trainer_threads >= 1


def test_final_weights_that_do_not_improve_keep_the_earlier_best(validation):
    """With lr=0 the final weights equal the step-5 weights, so step 5 stays the best."""
    _, result = run(validation, max_steps=6, lr=0.0, grad_clip=None)
    assert result.history["step"].tolist() == [5, 6]
    assert result.best_step == 5


def test_worker_init_limits_torch_to_one_thread():
    """Simulator workers run single-threaded so they leave the cores to the trainer."""
    before = torch.get_num_threads()
    try:
        _limit_worker_threads(0)
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_final_evaluation_can_reach_the_target(validation):
    """Regression: a target first reached at the final (off-schedule) evaluation was missed."""
    _, result = run(validation, max_steps=3, eval_every=100, target_val_loss=1e6)
    assert result.history["step"].tolist() == [3]
    assert result.time_to_target_s == pytest.approx(result.history["elapsed_s"].iloc[0])


def test_warns_when_training_on_the_validation_seed(validation, caplog):
    """Training on VALIDATION_SEED would score the model on its own training data."""
    stream = SimulationStream(ONE, seed=VALIDATION_SEED, batch_size=16)
    run(validation, stream=stream, max_steps=1)
    assert "VALIDATION_SEED" in caplog.text


def test_terminated_workers_are_deregistered_from_torch_sigchld_watch():
    """Regression: terminated workers stayed registered with torch's SIGCHLD watch.

    torch's handler then raised "DataLoader worker ... is killed by signal: Terminated" when a
    SIGCHLD arrived between terminate and reaping (about 1 run in 15). The race itself can't be
    triggered reliably, so check its cause: after exit the iterator must be deregistered.
    """
    stream = SimulationStream(ONE, seed=4, batch_size=4)
    with iterate_batches(stream, CoreBudget(sim_workers=2, trainer_threads=1)) as batches:
        next(batches)
        assert batches._worker_pids_set  # registered while running
    assert not batches._worker_pids_set
    del batches


def test_falls_back_to_torch_shutdown_if_private_api_changes(monkeypatch, caplog):
    """Without torch's private pid registry, workers are left to torch's own shutdown."""
    from torch.utils.data._utils import signal_handling

    monkeypatch.delattr(signal_handling, "_remove_worker_pids")
    stream = SimulationStream(ONE, seed=5, batch_size=4)
    with iterate_batches(stream, CoreBudget(sim_workers=1, trainer_threads=1)) as batches:
        next(batches)
    assert "Cannot deregister" in caplog.text
    monkeypatch.undo()  # torch's own shutdown (run when the iterator goes) needs the function
    del batches


def test_stream_start_resumes_at_a_batch():
    """A stream started at batch k yields the batches an unstarted stream yields from k."""
    whole = materialize(SimulationStream(ONE, seed=4, batch_size=3, n_batches=5), SERIAL)
    later = SimulationStream(ONE, seed=4, batch_size=3, n_batches=5)
    later.start = 2
    for a, b in zip(materialize(later, SERIAL), whole[2:], strict=True):
        torch.testing.assert_close(a["target"], b["target"])


def test_interrupted_training_resumes_to_the_uninterrupted_result(validation, tmp_path):
    """A run stopped at step 10 and resumed to step 25 ends exactly as one run of 25 steps."""
    config = {"eval_every": 5, "lr": 1e-2, "seed": 7}
    stream = SimulationStream(ONE, seed=0, batch_size=16)
    torch.manual_seed(0)  # the same initial weights for both runs
    whole = train(ToyPosterior(n_samples=1), stream, validation,
                  TrainConfig(max_steps=25, **config), SERIAL)  # fmt: skip
    checkpoint = tmp_path / "run.pt"
    torch.manual_seed(0)
    model = ToyPosterior(n_samples=1)
    first = train(model, stream, validation, TrainConfig(max_steps=10, **config), SERIAL,
                  checkpoint)  # fmt: skip
    assert first.steps == 10 and checkpoint.exists()
    resumed_model = ToyPosterior(n_samples=1)  # fresh weights: everything comes from the file
    resumed = train(resumed_model, stream, validation, TrainConfig(max_steps=25, **config),
                    SERIAL, checkpoint)  # fmt: skip
    assert stream.start == 0  # the caller's stream is untouched
    assert resumed.steps == 25 and resumed.simulations == whole.simulations
    assert resumed.history["val_loss"].tolist() == whole.history["val_loss"].tolist()
    assert resumed.best_step == whole.best_step
    assert resumed.best_val_loss == whole.best_val_loss


@pytest.mark.parametrize(("lr_cuts", "steps"), [(0, 15), (2, 35)])
def test_resuming_a_finished_run_stops_at_once(validation, tmp_path, lr_cuts, steps):
    """A checkpoint whose run had already plateaued (after its last cut) stops at once."""
    checkpoint = tmp_path / "run.pt"
    model = ToyPosterior(n_samples=1)
    config = TrainConfig(eval_every=5, max_steps=1000, patience=2, min_delta=100.0,
                         lr_cuts=lr_cuts)  # fmt: skip
    stream = SimulationStream(ONE, seed=0, batch_size=16)
    first = train(model, stream, validation, config, SERIAL, checkpoint)
    again = train(ToyPosterior(n_samples=1), stream, validation, config, SERIAL, checkpoint)
    assert first.stop_reason == again.stop_reason == "plateau"
    assert again.steps == first.steps == steps


def _resumed_against_whole(validation, tmp_path, budget, device="cpu"):
    """Final weights of a 12-step run and of the same run cut at step 6 and resumed."""
    config = {"eval_every": 3, "lr": 1e-2, "seed": 7, "device": device}
    stream = SimulationStream(ONE, seed=0, batch_size=16)
    torch.manual_seed(0)
    whole = ToyPosterior(n_samples=1)
    train(whole, stream, validation, TrainConfig(max_steps=12, **config), budget)
    checkpoint = tmp_path / f"run-{device}.pt"
    torch.manual_seed(0)
    model = ToyPosterior(n_samples=1)
    train(model, stream, validation, TrainConfig(max_steps=6, **config), budget, checkpoint)
    resumed = ToyPosterior(n_samples=1)
    train(resumed, stream, validation, TrainConfig(max_steps=12, **config), budget, checkpoint)
    return whole.state_dict(), resumed.state_dict()


def test_resume_with_loader_workers_gives_the_same_weights(validation, tmp_path):
    """With two simulator workers the resumed stream continues in order: identical weights."""
    whole, resumed = _resumed_against_whole(
        validation, tmp_path, CoreBudget(sim_workers=2, trainer_threads=1)
    )
    for key in whole:
        torch.testing.assert_close(whole[key].cpu(), resumed[key].cpu())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device")
def test_resume_on_a_gpu_device(validation, tmp_path):
    """Regression: a checkpoint loaded onto the GPU put the random state there and crashed."""
    whole, resumed = _resumed_against_whole(validation, tmp_path, SERIAL, device="mps")
    for key in whole:
        torch.testing.assert_close(whole[key].cpu(), resumed[key].cpu())


def test_checkpoint_of_another_model_names_the_file(validation, tmp_path):
    """A checkpoint that does not fit the model fails with its path, not a bare load error."""
    checkpoint = tmp_path / "run.pt"
    stream = SimulationStream(ONE, seed=0, batch_size=16)
    train(ToyPosterior(n_samples=1), stream, validation, TrainConfig(max_steps=3, eval_every=3),
          SERIAL, checkpoint)  # fmt: skip
    with pytest.raises(RuntimeError, match=r"run\.pt does not fit this model"):
        train(ToyPosterior(n_samples=1, hidden=16), stream, validation,
              TrainConfig(max_steps=6, eval_every=3), SERIAL, checkpoint)  # fmt: skip


def _capped(validation, max_steps, checkpoint=None, budget=SERIAL, eval_every=2):
    """Train with a cap of 3 fresh batches, then replay; returns the result and kept batches."""
    seen = []

    def replay(kept):
        """Record what the loop hands over and replay it (or the stream's first 3 batches)."""
        seen.append(kept)
        if kept is None:
            kept = materialize(SimulationStream(ONE, seed=0, batch_size=16, n_batches=3), SERIAL)
        return PoolStream(kept, seed=0, batch_size=16)

    stream = SimulationStream(ONE, seed=0, batch_size=16, n_batches=3)
    config = TrainConfig(max_steps=max_steps, eval_every=eval_every, lr=1e-2, seed=7)
    torch.manual_seed(0)
    model = ToyPosterior(n_samples=1)
    result = train(model, stream, validation, config, budget, checkpoint, replay)
    return model, result, seen


def test_simulation_cap_replays_the_batches_drawn(validation):
    """Past the cap, training goes on with the fresh batches it drew, not new simulations."""
    _, result, seen = _capped(validation, max_steps=7)
    assert result.stop_reason == "max_steps" and result.steps == 7
    assert result.replay_from_step == 3 and result.summary()["replay_from_step"] == 3
    assert len(seen) == 1 and len(seen[0]) == 3
    whole = materialize(SimulationStream(ONE, seed=0, batch_size=16, n_batches=3), SERIAL)
    for kept, fresh in zip(seen[0], whole, strict=True):
        torch.testing.assert_close(kept["target"], fresh["target"])


def test_simulation_cap_kept_from_loader_workers(validation):
    """With simulator workers the kept batches are still the stream's first, in order."""
    _, result, seen = _capped(validation, 5, budget=CoreBudget(sim_workers=2, trainer_threads=1))
    whole = materialize(SimulationStream(ONE, seed=0, batch_size=16, n_batches=3), SERIAL)
    assert result.replay_from_step == 3
    for kept, fresh in zip(seen[0], whole, strict=True):
        torch.testing.assert_close(kept["target"], fresh["target"])


def test_run_that_stops_before_the_cap_is_a_fresh_run(validation):
    """A run that ends before the cap never replays."""
    _, result, seen = _capped(validation, max_steps=2)
    assert result.replay_from_step is None and seen == []


def test_capped_run_resumed_while_replaying_ends_as_uninterrupted(validation, tmp_path):
    """Interrupted after the switch, a resumed run replays from the right batch: same weights."""
    whole, whole_result, _ = _capped(validation, max_steps=8)
    checkpoint = tmp_path / "run.pt"
    _capped(validation, max_steps=6, checkpoint=checkpoint)
    resumed, result, seen = _capped(validation, max_steps=8, checkpoint=checkpoint)
    assert seen == [None]  # the drawn batches are gone from memory: rebuilt from the stream
    assert result.replay_from_step == 3 and result.steps == 8
    assert result.history["val_loss"].tolist() == whole_result.history["val_loss"].tolist()
    for key, value in whole.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key])


def test_capped_run_resumed_before_the_cap_rebuilds_the_batches(validation, tmp_path):
    """Interrupted before the switch, the kept batches are incomplete: replay rebuilds them."""
    whole, _, _ = _capped(validation, max_steps=6)
    checkpoint = tmp_path / "run.pt"
    _capped(validation, max_steps=2, checkpoint=checkpoint)
    resumed, result, seen = _capped(validation, max_steps=6, checkpoint=checkpoint)
    assert seen == [None] and result.replay_from_step == 3
    for key, value in whole.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key])


def test_replay_needs_a_finite_stream(validation):
    """A cap means a finite fresh stream; an endless one is refused."""
    with pytest.raises(ValueError, match="finite"):
        train(ToyPosterior(n_samples=1), SimulationStream(ONE, seed=0, batch_size=16),
              validation, TrainConfig(max_steps=2), SERIAL, replay=lambda kept: None)  # fmt: skip


def test_capped_run_resumed_exactly_at_the_cap_switches_as_uninterrupted(validation, tmp_path):
    """A checkpoint at the cap's step: the loop switches after the random state is restored."""
    whole, whole_result, _ = _capped(validation, max_steps=6, eval_every=3)
    checkpoint = tmp_path / "run.pt"
    _capped(validation, max_steps=3, checkpoint=checkpoint, eval_every=3)
    resumed, result, seen = _capped(validation, 6, checkpoint=checkpoint, eval_every=3)
    assert seen == [None] and result.replay_from_step == 3
    assert result.history["val_loss"].tolist() == whole_result.history["val_loss"].tolist()
    for key, value in whole.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key])


def test_resumed_capped_run_that_had_stopped_does_not_rebuild_the_batches(validation, tmp_path):
    """A finished run past the cap stops at once, without reading or simulating the pool."""
    checkpoint = tmp_path / "run.pt"
    _capped(validation, max_steps=6, checkpoint=checkpoint)
    _, result, seen = _capped(validation, max_steps=6, checkpoint=checkpoint)
    assert seen == [] and result.steps == 6 and result.replay_from_step == 3


def test_simulation_cap_avoids_torchs_own_worker_shutdown(validation, monkeypatch):
    """Regression (review): switching at StopIteration ran torch's shutdown, which can hang."""
    from torch.utils.data import dataloader

    calls = []
    original = dataloader._MultiProcessingDataLoaderIter._shutdown_workers

    def spy(self):
        """Record a real (not already finished) torch shutdown, then run it."""
        if not getattr(self, "_shutdown", True):
            calls.append(self)
        return original(self)

    monkeypatch.setattr(dataloader._MultiProcessingDataLoaderIter, "_shutdown_workers", spy)
    _, result, _ = _capped(validation, 5, budget=CoreBudget(sim_workers=2, trainer_threads=1))
    assert result.replay_from_step == 3 and calls == []
