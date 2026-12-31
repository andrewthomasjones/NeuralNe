"""Two sessions that train at the same time, and so share a cache folder."""

import logging
import os
import shutil
import sys
import threading
import time

import pandas as pd
import pytest
import torch

from neuralne.design import SamplingDesign
from neuralne.io import files
from neuralne.nets import NeNetwork, preset
from neuralne.simulate import LogUniformPrior, SimulatorConfig
from neuralne.train import fit, registry
from neuralne.train.loop import CoreBudget, TrainConfig, TrainResult

DESIGN = SamplingDesign((10,), 20)


def save(root, steps):
    """Save a model whose weights and record both say how many steps it was trained for."""
    network = NeNetwork(preset("small"), DESIGN)
    with torch.no_grad():
        for weights in network.parameters():
            weights.fill_(steps)
    result = TrainResult(pd.DataFrame(), 0.0, steps, "max_steps", steps, steps, 0.0, 0.0, 0.0, None,
                         CoreBudget(0, 1))  # fmt: skip
    return registry.save_model(root, network, LogUniformPrior(), SimulatorConfig(),
                               TrainConfig(max_steps=steps), result, 0)  # fmt: skip


def saved(folder):
    """The steps that a saved model's weights and its record say."""
    model = registry.load_model(folder)
    return int(next(model.network.parameters()).flatten()[0]), model.meta["training"]["max_steps"]


def test_a_models_weights_and_record_are_of_one_session(tmp_path, monkeypatch):
    """Regression: the record of a long training could end up beside weights of a short one."""
    second = threading.Thread(target=save, args=(tmp_path, 2))
    save_text = registry.save_text

    def let_the_other_try_first(record, path):
        if threading.current_thread() is not second:
            second.start()
            second.join(timeout=0.5)
        save_text(record, path)

    monkeypatch.setattr(registry, "save_text", let_the_other_try_first)
    folder = save(tmp_path, 1)
    second.join()
    assert saved(folder) == (2, 2)
    assert sorted(path.name for path in folder.iterdir()) == ["meta.json", "model.pt"]


@pytest.mark.parametrize("contents", [None, ".DS_Store"])
def test_a_session_that_ended_while_saving_holds_up_no_other(
    tmp_path, monkeypatch, caplog, contents
):
    monkeypatch.setattr(files, "TURN_LIMIT_S", 0.2)
    folder = save(tmp_path, 1)
    (folder / files.TURN).mkdir()
    if contents:
        (folder / files.TURN / contents).touch()
    with caplog.at_level(logging.WARNING):
        save(tmp_path, 2)
    assert saved(folder) == (2, 2)
    assert not (folder / files.TURN).exists()
    assert "left by a run that ended while saving" in caplog.text


def test_a_turn_that_was_left_is_taken_over_by_one_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "TURN_LIMIT_S", 0.5)
    (tmp_path / files.TURN).mkdir()
    inside, most = [], []

    def take_turns():
        with files.one_at_a_time(tmp_path):
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.4)  # still at it when the other has waited for the limit
            inside.pop()

    first, later = (threading.Thread(target=take_turns) for _ in range(2))
    first.start()
    time.sleep(0.2)
    later.start()
    first.join()
    later.join()
    assert most == [1, 1]


def test_a_turn_that_cannot_be_removed_does_not_stop_a_save(tmp_path, monkeypatch):
    folder = save(tmp_path, 1)
    (folder / files.TURN).mkdir()
    os.utime(folder / files.TURN, (0, 0))
    monkeypatch.setattr(files.shutil, "rmtree", lambda *_, **__: None)
    monkeypatch.setattr(files.time, "sleep", lambda _: pytest.fail("waited"))
    save(tmp_path, 2)
    assert saved(folder) == (2, 2)


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="needs a folder that can't be written to")  # fmt: skip
def test_a_folder_that_cannot_be_written_to_fails_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(files.time, "sleep", lambda _: pytest.fail("waited"))
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(PermissionError), files.one_at_a_time(tmp_path):
            pass
    finally:
        tmp_path.chmod(0o700)


def test_a_failed_save_lets_the_next_go_ahead(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(registry, "save_text", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            save(tmp_path, 1)
    waits = []
    monkeypatch.setattr(files.time, "sleep", waits.append)
    assert saved(save(tmp_path, 2)) == (2, 2)
    assert waits == []


@pytest.mark.parametrize("error", [None, FileExistsError, PermissionError])
def test_simulations_go_on_when_another_session_removes_the_parts(
    tmp_path, monkeypatch, caplog, error
):
    """Regression: the other session finishes, and removes the folder a part is being saved in."""
    torch_save = torch.save
    removed = []

    def removed_meanwhile(batches, handle):
        torch_save(batches, handle)
        parts = list(tmp_path.glob("*.parts"))
        if parts and not removed:
            removed.append(parts[0])
            torch_save([], parts[0].with_suffix(".pt"))  # which it does first
            shutil.rmtree(parts[0])
            if error:  # as the system may say it instead, by when the folder goes
                raise error

    monkeypatch.setattr(files.torch, "save", removed_meanwhile)
    monkeypatch.setattr(fit, "POOL_ROUNDS", 1)
    wanted = (DESIGN, 3, 4, 12, LogUniformPrior(10, 100), SimulatorConfig(), CoreBudget(0, 1))
    with caplog.at_level(logging.WARNING):
        batches = fit.simulated_pool(*wanted, tmp_path)
    assert len(removed) == 1
    assert "Could not save pool part" in caplog.text
    assert [path.suffix for path in tmp_path.iterdir()] == [".pt"]
    again = fit.simulated_pool(*wanted, tmp_path)
    assert len(batches) == len(again) == 3
    assert all(torch.equal(a, b) for x, y in zip(batches, again, strict=True)
               for a, b in zip(torch.utils._pytree.tree_leaves(x),
                               torch.utils._pytree.tree_leaves(y), strict=True))  # fmt: skip


def test_a_full_disk_stops_the_simulations_at_once(tmp_path, monkeypatch):
    tries = []

    def full(*_):
        tries.append(1)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(files.torch, "save", full)
    monkeypatch.setattr(fit, "POOL_ROUNDS", 1)
    with pytest.raises(OSError, match="No space left"):
        fit.simulated_pool(DESIGN, 3, 4, 8, LogUniformPrior(10, 100), SimulatorConfig(),
                           CoreBudget(0, 1), tmp_path)  # fmt: skip
    assert len(tries) == 1
