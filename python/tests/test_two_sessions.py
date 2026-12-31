"""Two sessions that train at the same time, and so share a cache folder."""

import contextlib
import errno
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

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


class Clock:
    """Time that passes only while the code under test waits, so that no test does."""

    def __init__(self, most=0.0):
        """Start at 0; waiting for longer than `most` seconds in all fails the test."""
        self.now, self.most = 0.0, most

    def monotonic(self):
        """The time."""
        return self.now

    def sleep(self, seconds):
        """Let the time pass."""
        self.now += seconds
        if self.now > self.most:
            pytest.fail(f"waited for {self.now:.2f} s")


def test_a_models_weights_and_record_are_of_one_session(tmp_path, monkeypatch):
    """Regression: the record of a long training could end up beside weights of a short one."""
    tried = threading.Event()  # the second session has found the lock held, or has saved

    def wait(seconds):
        tried.set()
        time.sleep(seconds)

    def save_second():
        try:
            save(tmp_path, 2)
        finally:
            tried.set()

    second = threading.Thread(target=save_second)
    save_text = registry.save_text

    def let_the_other_try_first(record, path):
        if threading.current_thread() is not second:
            second.start()
            assert tried.wait(60)
        save_text(record, path)

    monkeypatch.setattr(files, "time", SimpleNamespace(monotonic=time.monotonic, sleep=wait))
    monkeypatch.setattr(registry, "save_text", let_the_other_try_first)
    folder = save(tmp_path, 1)
    second.join(60)
    assert not second.is_alive()
    assert saved(folder) == (2, 2)
    # The lock's file stays: one that removed it could let two sessions each lock a file of its own.
    assert sorted(path.name for path in folder.iterdir()) == ["meta.json", "model.pt", files.LOCK]


# A session that goes on saving: in a process of its own, as only that can be killed.
SAVING = """
import sys, time
from neuralne.io import files
with files.one_at_a_time(sys.argv[1]):
    print("saving", flush=True)
    time.sleep(120)
"""


def test_a_session_killed_while_saving_holds_up_no_other(tmp_path, monkeypatch, caplog):
    folder = save(tmp_path, 1)
    killed = subprocess.Popen([sys.executable, "-c", SAVING, str(folder)],
                              stdout=subprocess.PIPE, text=True)  # fmt: skip
    try:
        assert killed.stdout.readline() == "saving\n"
        with monkeypatch.context() as patch, caplog.at_level(logging.WARNING):
            patch.setattr(files, "time", Clock(most=files.LOCK_LIMIT_S + 1))
            with files.one_at_a_time(folder):
                pass
        assert "another run has held" in caplog.text  # so it did hold the lock
        caplog.clear()
    finally:
        killed.kill()
        killed.wait()
        killed.stdout.close()
    monkeypatch.setattr(files, "LOCK_LIMIT_S", 10.0)  # real seconds, should the lock outlive it
    with caplog.at_level(logging.WARNING):
        save(tmp_path, 2)
    assert "lock" not in caplog.text
    assert saved(folder) == (2, 2)


def test_a_save_goes_ahead_when_another_holds_the_lock_for_too_long(tmp_path, monkeypatch, caplog):
    folder = save(tmp_path, 1)
    clock = Clock(most=files.LOCK_LIMIT_S + 1)
    unlock, freed = files._unlock, []
    monkeypatch.setattr(files, "time", clock)
    monkeypatch.setattr(files, "_unlock", lambda handle: (freed.append(handle), unlock(handle)))
    with files.one_at_a_time(folder), caplog.at_level(logging.WARNING):
        save(tmp_path, 2)  # each use opens the file itself, so this one is held off like another's
        assert freed == []  # it has no lock to free
    assert clock.now == pytest.approx(files.LOCK_LIMIT_S, abs=files.LOCK_POLL_S)
    assert f"which another run has held for {files.LOCK_LIMIT_S:.0f} s" in caplog.text
    assert saved(folder) == (2, 2)
    with files.one_at_a_time(folder):  # and the next need not wait
        assert clock.now == pytest.approx(files.LOCK_LIMIT_S, abs=files.LOCK_POLL_S)


def test_a_save_goes_ahead_where_files_cannot_be_locked(tmp_path, monkeypatch, caplog):
    folder = save(tmp_path, 1)

    def unsupported(_):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(files, "_lock", unsupported)
    monkeypatch.setattr(files, "_unlock", lambda _: pytest.fail("freed a lock it never had"))
    monkeypatch.setattr(files, "time", Clock())
    with caplog.at_level(logging.WARNING):
        save(tmp_path, 2)
    assert "which failed: [Errno" in caplog.text
    assert "No locks available" in caplog.text
    assert saved(folder) == (2, 2)


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="needs a file that can't be opened")  # fmt: skip
def test_a_lock_file_of_another_person_does_not_lose_a_model(tmp_path, caplog):
    folder = save(tmp_path, 1)
    (folder / files.LOCK).chmod(0)
    with caplog.at_level(logging.WARNING):
        save(tmp_path, 2)
    assert saved(folder) == (2, 2)
    assert "Saving without the lock" in caplog.text


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="needs a folder that can't be written to")  # fmt: skip
def test_a_folder_that_cannot_be_written_to_fails_at_once(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(files, "time", Clock())
    tmp_path.chmod(0o500)
    try:
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(PermissionError),
            files.one_at_a_time(tmp_path),
        ):
            pytest.fail("went ahead")
    finally:
        tmp_path.chmod(0o700)
    assert "lock" not in caplog.text


def test_a_failed_save_lets_the_next_go_ahead(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(registry, "save_text", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            save(tmp_path, 1)
    monkeypatch.setattr(files, "time", Clock())
    assert saved(save(tmp_path, 2)) == (2, 2)


@pytest.mark.parametrize("fails", [False, True])
def test_the_lock_is_freed_though_a_copy_of_the_open_file_remains(tmp_path, monkeypatch, fails):
    """A process started meanwhile has such a copy for as long as it runs."""
    lock, copies = files._lock, []

    def lock_and_copy(handle):
        lock(handle)
        copies.append(os.dup(handle))

    monkeypatch.setattr(files, "_lock", lock_and_copy)
    with contextlib.suppress(ZeroDivisionError), files.one_at_a_time(tmp_path):
        assert not fails or 1 / 0
    monkeypatch.setattr(files, "time", Clock())
    try:
        with files.one_at_a_time(tmp_path):
            pass
    finally:
        for copy in copies:
            os.close(copy)
    assert len(copies) == 2


def test_the_lock_file_is_closed_and_an_error_then_loses_nothing(tmp_path, monkeypatch):
    close, closed = os.close, []

    def close_and_complain(handle):
        close(handle)
        closed.append(handle)
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(files.os, "close", close_and_complain)
    with files.one_at_a_time(tmp_path):
        pass
    assert len(closed) == 1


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
