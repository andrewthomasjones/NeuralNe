"""Stopping a run at the moments when Python itself can be left with a lock that stays locked."""

import json
import signal
import subprocess
import sys
import threading

import pytest

from neuralne.codes import MESSAGE_FORMAT
from neuralne.train.loop import _interrupts_held

# Interrupts itself as `Queue.put` is about to release the queue's lock, while the workers are
# started or later. Timed from outside, this happens about once in many thousand stops.
SCRIPT = """
import os, signal, sys, threading, traceback
from neuralne.design import SamplingDesign
from neuralne.train.data import SimulationStream
from neuralne.train.loop import CoreBudget, materialize
from multiprocessing.process import BaseProcess

leave, main, stops = threading.Condition.__exit__, threading.get_ident(), []

def leave_or_stop(lock, *error):
    if threading.get_ident() == main and not stops:
        names = [frame.name for frame in traceback.extract_stack()]
        if names[-2] == "put" and ("iter" if "__iter__" in names else "next") == sys.argv[1]:
            stops.append(1)
            os.kill(os.getpid(), signal.SIGINT)
    return leave(lock, *error)

def stop_again(usual):
    def wrapped(*arguments):
        if len(stops) == 1:
            stops.append(2)
            os.kill(os.getpid(), signal.SIGINT)
        return usual(*arguments)
    return wrapped

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)  # ignored in a shell's background
    threading.Condition.__exit__ = leave_or_stop
    if sys.argv[2] == "during":  # the clean-up
        BaseProcess.terminate = stop_again(BaseProcess.terminate)
    if sys.argv[2] == "before":  # it puts signals off
        signal.getsignal = stop_again(signal.getsignal)
    stream = SimulationStream(SamplingDesign((10,), 20), seed=0, batch_size=4, n_batches=50)
    try:
        materialize(stream, CoreBudget(sim_workers=2, trainer_threads=1))
    except KeyboardInterrupt:
        print("stopped", len(stops))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill ends the process on Windows")
@pytest.mark.parametrize("moment", ["iter", "next"])
@pytest.mark.parametrize(("second", "stops"), [("none", 1), ("during", 2), ("before", 2)])
def test_an_interrupt_that_leaves_a_queue_locked_still_stops_the_run(
    tmp_path, moment, second, stops
):
    """Regression: cleaning up waited for that lock for ever, or did once it was interrupted too."""
    script = tmp_path / "stop.py"
    script.write_text(SCRIPT)
    run = subprocess.run(
        [sys.executable, script, moment, second],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    assert run.stdout == f"stopped {stops}\n"
    assert "Exception ignored" not in run.stderr


def test_interrupts_are_held_and_then_delivered():
    steps = []
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt), _interrupts_held():
            signal.raise_signal(signal.SIGINT)
            steps.append("done")
        assert steps == ["done"]
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, before)


def test_an_interrupt_that_is_ignored_stays_ignored():
    """As in a job that a shell runs in the background."""
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with _interrupts_held():
            signal.raise_signal(signal.SIGINT)
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, before)


class ToldToStopError(Exception):
    """Raised by the handlers of these tests."""


def _stop(*_):
    raise ToldToStopError


@pytest.mark.parametrize("change", [1, 3])
def test_an_interrupt_while_the_handlers_change_leaves_them_working(monkeypatch, change):
    """Regression: Ctrl-C then did nothing for the rest of the run."""
    numbers = (signal.SIGINT, signal.SIGTERM)
    before = [signal.signal(number, _stop) for number in numbers]
    calls, real = [], signal.signal

    def change_and_stop(number, handler):
        old = real(number, handler)
        if number in numbers:
            calls.append(number)
            if len(calls) == change:  # 1: one of two is held; 3: one of two is back
                signal.raise_signal(signal.SIGTERM if change == 1 else signal.SIGINT)
        return old

    try:
        with monkeypatch.context() as patch:
            patch.setattr(signal, "signal", change_and_stop)
            with pytest.raises(ToldToStopError), _interrupts_held():
                pass
        for number in numbers:
            with pytest.raises(ToldToStopError):
                signal.raise_signal(number)
    finally:
        for number, handler in zip(numbers, before, strict=True):
            signal.signal(number, handler)


def test_nothing_is_held_in_another_thread():
    """Python refuses to change what a signal does from any but the main thread."""
    steps = []

    def work():
        with _interrupts_held():
            steps.append("done")

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert steps == ["done"]


LOST = """
import os, signal, sys
from neuralne import cli, remote
from neuralne.events import Progress

class Cleared:
    def __del__(self):
        os.kill(os.getpid(), getattr(signal, sys.argv[2]))
        sum(range(1000))  # Python sees to the signal here

signal.signal(getattr(signal, sys.argv[2]), signal.SIG_DFL)  # ignored in a shell's background
remote.interrupt_when_stopped()
event = Progress("a", population=None, number=1, count=1, stage="simulating", done=0)
show = {"cli": cli, "remote": remote}[sys.argv[1]]._show_progress
show(event)
Cleared()
print("lost")
try:
    show(event)
except KeyboardInterrupt:
    print("stopped")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill ends the process on Windows")
@pytest.mark.parametrize("way", ["cli", "remote"])
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_an_interrupt_that_python_drops_still_stops_the_run(way, name):
    """Regression: the run went on, as if it had not been told to stop."""
    run = subprocess.run([sys.executable, "-c", LOST, way, name], capture_output=True, text=True,
                         timeout=20, check=True)  # fmt: skip
    assert run.stdout.splitlines()[-2:] == ["lost", "stopped"]
    assert "Exception ignored" in run.stderr


LOST_AT_THE_END = """
import json, os, signal, sys
import neuralne
from neuralne import cli

class Cleared:
    def __del__(self):
        os.kill(os.getpid(), signal.SIGTERM)
        sum(range(1000))  # Python sees to the signal here

def work(*_, **__):
    Cleared()
    return 1

signal.signal(signal.SIGTERM, signal.SIG_DFL)
cli.COMMANDS["cache"] = neuralne.cache_size = work
sys.argv[0] = "neuralne"
sys.exit(cli.main())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill ends the process on Windows")
@pytest.mark.parametrize("way", ["cli", "remote"])
def test_an_interrupt_that_python_drops_at_the_end_is_not_a_success(tmp_path, way):
    """Regression: the run said that all was well, although it was told to stop."""
    request, result = tmp_path / "request.json", tmp_path / "result.json"
    request.write_text(json.dumps({"format": MESSAGE_FORMAT, "function": "cache_size"}))
    options = ["cache"] if way == "cli" else ["run", request, result]
    run = subprocess.run([sys.executable, "-c", LOST_AT_THE_END, *options], capture_output=True,
                         text=True, timeout=20, check=False)  # fmt: skip
    assert "Exception ignored" in run.stderr
    assert run.returncode == 130
    if way == "remote":
        assert json.loads(result.read_text())["error"]["code"] == "interrupted"
