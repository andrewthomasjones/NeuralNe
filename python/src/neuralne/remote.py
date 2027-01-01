"""Run one function for another program, such as the R package, that starts Python as a process.

The caller writes a JSON request, `{"format", "caller", "function", "arguments"}`, and reads a JSON
result: `{"ok": true, "value": ...}` or `{"ok": false, "error": {"code", "type", "message"}}`, both
with `format`, `version` (this package's) and `warnings` (all those given, each with `code`,
`label`, `population` and `message`). `neuralne.ERROR_CODES` and `neuralne.WARNING_CODES` explain
the codes. No result file means that Python could not start, was stopped, or could not write there.
Meanwhile warnings and progress go to stdout, one a line: `PREFIX` and then JSON. Anything else
printed there is not ours. Tracebacks go to stderr.

`format` is the number of the message format, `MESSAGE_FORMAT`, which `neuralne --version` prints. A
request in another format is refused before any work, whatever the two packages' versions are;
`caller` is the caller's name and version, in one string, for that error. The number goes up only
when a change would break the other side: new fields and new warning codes don't. In every format,
the request keeps `format` and `caller`, and the result `format`, `version`, `ok` and `error` with
its `code` and `message`, so that the two sides can always tell each other.

JSON has no NaN or infinity, so those are the strings "NaN", "Inf" and "-Inf". An argument that is
None in Python is `null`.

The exit status is 0, 1 after an error, 130 if interrupted, 3 if the caller went away
(`--stop-with-parent`), or 2 if the command line itself was wrong.
"""

import json
import math
import multiprocessing
import os
import signal
import sys
import threading
import traceback
import warnings
from collections.abc import Callable
from dataclasses import asdict, fields, is_dataclass
from functools import partial
from multiprocessing.process import BaseProcess
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
import pandas as pd

import neuralne
from neuralne.codes import MESSAGE_FORMAT
from neuralne.events import NeWarning, Progress, WorkerStoppedError
from neuralne.simulate.wright_fisher import SimulationError

PREFIX = "@neuralne "
FUNCTIONS = ("cache_size", "cached_models", "check_data", "clear_cache", "estimate_ne",
             "load_model", "read_genepop", "simulate_pop", "train_ne_model",
             "write_genepop")  # fmt: skip
WITH_PROGRESS = ("estimate_ne", "simulate_pop", "train_ne_model")


class VersionMismatchError(ValueError):
    """The caller and this package use different message formats."""


# The first that fits an error gives its code.
ERRORS: tuple[tuple[type[BaseException], str], ...] = (
    (KeyboardInterrupt, "interrupted"),
    (FileNotFoundError, "file_not_found"),
    (OSError, "file_error"),
    (VersionMismatchError, "version_mismatch"),
    (ValueError, "invalid_input"),
    (SimulationError, "simulation_failed"),
    (WorkerStoppedError, "worker_stopped"),
    (MemoryError, "out_of_memory"),
)


def run(request: Path, result: Path) -> int:
    """Carry out a request.

    Args:
        request: JSON file to read.
        result: JSON file to write.

    Returns:
        The exit status: 0, 130 if interrupted, or 1.
    """
    draft = result.with_name(f"{result.name}.partial")
    try:
        draft.touch()  # now, rather than find out after an hour of training
        result.unlink(missing_ok=True)  # an old one would look like this run's if it is stopped
    except OSError as error:
        print(f"neuralne: can't write the result: {error}", file=sys.stderr)
        return 1
    status = 0
    given: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("always", NeWarning)
        warnings.showwarning = partial(_show_warning, given)
        try:
            answer = {"ok": True, "value": plain(_call(json.loads(request.read_text("utf-8"))))}
            stop_if_interrupted()
        except (Exception, KeyboardInterrupt) as error:
            traceback.print_exc()
            code = next((code for kind, code in ERRORS if isinstance(error, kind)), "internal")
            detail = {"code": code, "type": type(error).__name__, "message": str(error)}
            answer = {"ok": False, "error": detail}
            status = 130 if code == "interrupted" else 1
    answer |= {"format": MESSAGE_FORMAT, "version": neuralne.__version__, "warnings": given}
    draft.write_text(json.dumps(answer, allow_nan=False), encoding="utf-8")
    draft.replace(result)  # so that a result that is there is a whole one
    return status


def _call(request: dict[str, Any]) -> Any:
    """Call the function a request names.

    Args:
        request: The request.

    Returns:
        What the function returns.

    Raises:
        ValueError: If there is no such function, or it does not take those arguments.
        VersionMismatchError: If the request is in another message format.
    """
    if not isinstance(request, dict):
        raise ValueError("a request is an object with a function and its arguments")
    _check_format(request)
    name, arguments = request.get("function"), request.get("arguments") or {}
    if not isinstance(arguments, dict):
        raise ValueError("a request's arguments are an object, each by its name")
    arguments = dict(arguments)
    if name not in FUNCTIONS:
        raise ValueError(f"no function {name!r}: choose from {', '.join(FUNCTIONS)}")
    try:
        if training := arguments.pop("training", None):
            arguments["training"] = neuralne.TrainingOptions(**training)
        if name in WITH_PROGRESS:
            arguments["progress"] = _show_progress
        call: Callable[..., Any] = OWN[name] if name in OWN else getattr(neuralne, name)
        _check_arguments(call, arguments)
    except TypeError as error:
        caller = request.get("caller") or "the caller"
        raise ValueError(f"{error} (from {caller} to neuralne {neuralne.__version__})") from error
    return call(**arguments)


def _load_model(directory: str) -> dict[str, Any]:
    """A trained model's record, from its folder: `NeModel.load` for another program.

    Args:
        directory: The folder.

    Returns:
        What is sent of a model.

    Raises:
        ValueError: If the record lacks something.
    """
    model = neuralne.NeModel.load(directory)
    try:
        return plain(model)
    except (KeyError, TypeError) as error:
        raise ValueError(f"the model in {directory} is damaged, or was made by another version "
                         "of neuralne: train it again") from error  # fmt: skip


def _write_genepop(
    path: str, genotypes: list[Any], individuals: list[list[str]], loci: list[str], markers: str
) -> Path:
    """Write a genepop file: `PopSamples.write_genepop` for another program.

    Args:
        path: File to write.
        genotypes: For each sample, allele codes by individual, locus and copy; 0 is missing.
        individuals: For each sample, the individuals' names.
        loci: The loci's names.
        markers: "snps" or "microsatellites".

    Returns:
        The path.

    Raises:
        ValueError: If the samples can't be written.
    """
    try:
        arrays = tuple(np.array(sample) for sample in genotypes)
    except ValueError as error:  # NumPy's own words would mean little to the caller
        raise ValueError("each individual must have two alleles at every locus") from error
    samples = neuralne.PopSamples(
        genotypes=arrays,
        individuals=tuple(tuple(names) for names in individuals),
        loci=tuple(loci),
        markers=markers,
    )
    return samples.write_genepop(path)


# What Python programs do with a method.
OWN: dict[str, Callable[..., Any]] = {"load_model": _load_model, "write_genepop": _write_genepop}


def _check_format(request: dict[str, Any]) -> None:
    """Check that the caller uses this package's message format.

    Args:
        request: The request.

    Raises:
        ValueError: If it does not say which format it is in.
        VersionMismatchError: If it is another one.
    """
    number, caller = request.get("format"), request.get("caller") or "the calling program"
    whole = isinstance(number, int) or (isinstance(number, float) and number.is_integer())
    if isinstance(number, bool) or not whole:
        raise ValueError(f"a request's format is the number of its message format, got {number!r}")
    if number == MESSAGE_FORMAT:
        return
    ours = f"the Python package neuralne {neuralne.__version__} (message format {MESSAGE_FORMAT})"
    theirs = f"{caller} (message format {number:g})"
    if number < MESSAGE_FORMAT:
        raise VersionMismatchError(
            f"{theirs} is older than {ours}, and they can't work together: update the R package"
        )
    raise VersionMismatchError(
        f"{ours} is older than {theirs}, and they can't work together: run install_neuralne() in R "
        "or, if you use a Python of your own, pip install --upgrade neuralne there"
    )


def _check_arguments(call: Callable[..., Any], arguments: dict[str, Any]) -> None:
    """Check that a function takes these arguments, before any work starts.

    Args:
        call: The function.
        arguments: Its arguments by name.

    Raises:
        TypeError: If one is unknown or missing.
    """
    import inspect

    inspect.signature(call).bind(**arguments)


def plain(value: Any) -> Any:
    """A result as values that JSON can hold.

    Args:
        value: Anything a public function returns.

    Returns:
        Dictionaries, lists, strings, numbers, booleans and None. A data frame is a dictionary
        of columns. An object is a dictionary of its fields, or of what its `sent_fields()` lists.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Inf" if value > 0 else "-Inf"
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        listed = getattr(value, "sent_fields", None)
        names = listed() if listed else [field.name for field in fields(value)]
        return {name: plain(getattr(value, name)) for name in names}
    if isinstance(value, pd.DataFrame):
        return {str(name): plain(list(value[name])) for name in value.columns}
    if isinstance(value, dict):
        return {str(key): plain(each) for key, each in value.items()}
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, list | tuple):
        return [plain(each) for each in value]
    raise TypeError(f"a {type(value).__name__} can't be passed on as JSON")


def stop_with_parent() -> None:
    """End this process when the program that started it goes away.

    The parent holds the other end of stdin, which closes when it ends however that happens. Not
    on Windows: a thread waiting on stdin there stops Python's libraries from loading, and R's
    processx already ends the process.
    """
    if sys.platform == "win32":
        return
    starting = threading.Lock()
    start = BaseProcess.start
    owner = os.getpid()

    def start_alone(process: BaseProcess) -> None:
        """Start a worker, unless this process is ending.

        Args:
            process: The worker.
        """
        if os.getpid() != owner:  # a forked worker, whose copy of the lock is never released
            start(process)
            return
        with starting:
            start(process)

    def wait() -> None:
        """Read stdin to its end, then exit at once."""
        while os.read(0, 1024):  # not sys.stdin, whose lock would be held at a normal exit
            pass
        # A worker is listed only once its start is complete, so let that finish and allow no more:
        # one that was missed would carry on alone. The limit is in case the start itself is stuck.
        starting.acquire(timeout=10)
        # Workers don't notice for as long as they are busy, or waiting to hand over a batch.
        for worker in multiprocessing.active_children():
            worker.kill()
        os._exit(3)

    BaseProcess.start = start_alone
    threading.Thread(target=wait, daemon=True).start()


def interrupt_when_stopped() -> None:
    """Treat being told to stop, or losing the terminal, as Ctrl-C, and remember that it came.

    By default either ends Python at once, and the workers it started carry on without it.
    """
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)  # Windows has no SIGHUP
        usual = (signal.SIG_DFL, signal.default_int_handler)
        if number is not None and signal.getsignal(number) in usual:  # not under nohup
            signal.signal(number, _interrupt)


_interrupts: list[int] = []


def _interrupt(number: int, frame: FrameType | None) -> None:
    """Interrupt what is running.

    Args:
        number: The signal.
        frame: What is running.
    """
    _interrupts.append(number)
    signal.default_int_handler(number, frame)


def stop_if_interrupted() -> None:
    """Interrupt a run that goes on although it was interrupted.

    Python drops an error that is raised while it clears an object away, and KeyboardInterrupt is
    raised wherever Python happens to be. Called with each report of progress, which there is none
    of while a run is ending, and once the work is done, for functions that report none.

    Raises:
        KeyboardInterrupt: If there was an interrupt.
    """
    if _interrupts:
        raise KeyboardInterrupt


def _send(event: str, content: dict[str, Any]) -> None:
    """Write one line for the caller.

    Args:
        event: "progress" or "warning".
        content: Its details.
    """
    print(PREFIX + json.dumps({"event": event, **plain(content)}, allow_nan=False), flush=True)


def _show_progress(progress: Progress) -> None:
    """Send progress to the caller.

    Args:
        progress: The progress.

    Raises:
        KeyboardInterrupt: If the run was interrupted before.
    """
    stop_if_interrupted()
    _send("progress", asdict(progress))


def _show_warning(
    given: list[dict[str, Any]], message: Warning | str, category: type[Warning], *rest: Any
) -> None:
    """Send this package's warnings to the caller, and others to stderr.

    Args:
        given: Where to add one of this package's, for the result.
        message: The warning.
        category: Its class.
        rest: Where it came from.
    """
    if isinstance(message, NeWarning):
        text = {name: getattr(message, name) for name in ("code", "label", "population", "message")}
        given.append(text)
        _send("warning", text)
    else:
        print(warnings.formatwarning(message, category, *rest[:2]), file=sys.stderr)
