"""Stopping a run at the moments when Python itself can be left with a lock that stays locked."""

import signal
import subprocess
import sys
import threading

import pytest

from neuralne.train.loop import _interrupts_held

# Interrupts itself as `Queue.put` is about to release the queue's lock, while the workers are
# started or later. Timed from outside, this happens about once in many thousand stops.
SCRIPT = """
import os, signal, sys, threading, traceback
from neuralne.design import SamplingDesign
from neuralne.train.data import SimulationStream
from neuralne.train.loop import CoreBudget, materialize

leave, main, stops = threading.Condition.__exit__, threading.get_ident(), []

def leave_or_stop(lock, *error):
    if threading.get_ident() == main and not stops:
        names = [frame.name for frame in traceback.extract_stack()]
        if names[-2] == "put" and ("iter" if "__iter__" in names else "next") == sys.argv[1]:
            stops.append(1)
            os.kill(os.getpid(), signal.SIGINT)
    return leave(lock, *error)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)  # ignored in a shell's background
    threading.Condition.__exit__ = leave_or_stop
    stream = SimulationStream(SamplingDesign((10,), 20), seed=0, batch_size=4, n_batches=50)
    try:
        materialize(stream, CoreBudget(sim_workers=2, trainer_threads=1))
    except KeyboardInterrupt:
        print("stopped", len(stops))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill ends the process on Windows")
@pytest.mark.parametrize("moment", ["iter", "next"])
def test_an_interrupt_that_leaves_a_queue_locked_still_stops_the_run(tmp_path, moment):
    """Regression: cleaning up waited for that lock for ever."""
    script = tmp_path / "stop.py"
    script.write_text(SCRIPT)
    run = subprocess.run(
        [sys.executable, script, moment], capture_output=True, text=True, timeout=60, check=True
    )
    assert run.stdout == "stopped 1\n"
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
                         timeout=60, check=True)  # fmt: skip
    assert run.stdout.splitlines()[-2:] == ["lost", "stopped"]
    assert "Exception ignored" in run.stderr
