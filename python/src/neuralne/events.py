"""Warnings with codes, and progress, for whoever called: a Python user, the command line or R.

Most modules only write log messages. While a public function runs, `listening`
watches those modules' loggers and turns the messages that matter to a user into a `NeWarning`
(through Python's `warnings`) or a `Progress`. A message is known by the start of its text, so a
test checks that every warning in the package is listed here, as handled or as ignored.
"""

import logging
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import FrameType
from typing import Any, Literal

_label: ContextVar[str] = ContextVar("label", default="")
_population: ContextVar[int | None] = ContextVar("population", default=None)
_place: ContextVar[tuple[int, int]] = ContextVar("place", default=(1, 1))
# Warnings already given by the function that is running, which may describe the data twice.
_given: ContextVar[set[tuple[str, str]] | None] = ContextVar("given", default=None)


# FIXME_AI
class NeWarning(Warning):
    """Something about the data or the fitting that a user should know.

    **AI-written draft, awaiting review.**

    Most come from the package's log messages, so `logging.disable()` silences them.

    Attributes:
        code: What kind of warning it is, such as "loci_dropped": `WARNING_CODES` lists them.
            Codes stay the same when the wording changes.
        label: The file or population it is about, or "".
        population: The population's number in its file, from 1, or None if it is not about one.
        message: The explanation.
    """

    def __init__(
        self, code: str, message: str, label: str = "", population: int | None = None
    ) -> None:
        """Make the warning (see the class for its arguments)."""
        super().__init__(f"{label}: {message}" if label else message)
        self.code = code
        self.label = label
        self.population = population
        self.message = message

    def __reduce__(self) -> tuple[type, tuple[str, str, str, int | None]]:
        """Let the warning pass between processes, though its text holds the label too."""
        return type(self), (self.code, self.message, self.label, self.population)


# FIXME_AI
@dataclass(frozen=True)
class Progress:
    """How far the work has come.

    **AI-written draft, awaiting review.**

    Attributes:
        label: The file or population being worked on.
        population: The population's number in its file, from 1; None for samples over time.
        number: Which of the models that the call needs this is, from 1.
        count: How many models the call needs, with any that are already fitted.
        stage: "checking" (the data, if asked for), "simulating" (before training), "training" or
            "trained".
        done: Batches simulated so far, or fitting steps. Before fitting, the datasets that
            test the model are simulated, in two sets, and for some data then those it learns from:
            each set is counted from the start.
        total: Batches to simulate, or None if that is not known yet. None while fitting, which ends
            when it stops improving.
        elapsed: Seconds of fitting so far, or None.
        loss: The latest validation loss (lower is better), or None.
        differs: Before a model is fitted although others are kept: the settings that stop the
            closest of them from being used, with commas between them. Set only when `available`
            is False and a cached model exists; else None.
        data: Which datasets are being simulated: "validation" or "calibration" (those that test
            the model), or "training" (those it learns from; the API value keeps its name); None
            otherwise, such as during a check.
        available: False when the cache was looked in for a model to reuse and none could be
            used; None otherwise.
    """

    label: str
    stage: Literal["checking", "simulating", "training", "trained"]
    done: int
    total: int | None = None
    elapsed: float | None = None
    loss: float | None = None
    population: int | None = None
    number: int = 1
    count: int = 1
    differs: str | None = None
    data: Literal["validation", "calibration", "training"] | None = None
    available: bool | None = None


class WorkerStoppedError(RuntimeError):
    """A process that simulates data stopped before it was done."""


Listener = Callable[[Progress], None]


def _count(n: int, one: str, many: str) -> str:
    """A number with its noun.

    Args:
        n: How many.
        one: The noun for one.
        many: The noun for any other number.

    Returns:
        Such as "1 locus" or "3 loci".
    """
    return f"{n} {one if n == 1 else many}"


def _dropped(why: str) -> Callable[..., str]:
    """How to explain loci left out.

    Args:
        why: Why they were.

    Returns:
        The function that takes the log message's values, the loci left out first and those that
        remain last.
    """
    return lambda n, *rest: f"left out {_count(n, 'locus', 'loci')} {why}; {rest[-1]} remain"


# Start of the log message: the code, and the user's version of the message from its values.
WARNINGS: dict[str, tuple[str, Callable[..., str]]] = {
    "Dropped %d locus/loci (monomorphic": ("loci_dropped", _dropped(
        "with no variation, or with a rarer allele below the frequency filter")),
    "Dropped %d monomorphic or uncalled": ("loci_dropped", _dropped("with no variation")),
    "%d locus/loci have more alleles": ("alleles_lumped", lambda n: (
        f"more alleles at {_count(n, 'locus', 'loci')} than the model was fitted for: "
        "the rarest are counted as one")),
    "Missing-call rate %.3f is outside": ("missing_rate_outside_model", lambda rate, _: (
        f"{rate:.1%} of genotypes are missing, too far from the rate the model was fitted for: "
        "fit a model for these data")),
    "Could not simulate %d of %d": ("simulations_skipped", lambda skipped, n: (
        f"could not simulate {skipped} of {n} datasets, most of them with a small Ne, as too few "
        "of their loci varied enough: they were left out")),
    "Training waited for simulations": ("slow_simulation", lambda percent, *_: (
        f"fitting an NPE model waited for simulations {percent:.0f}% of the time: more cores, or "
        "a number for max_sims, would make it faster")),
    "Resuming training from %s": ("training_resumed", lambda path, steps, seconds: (
        f"continuing an interrupted fitting run from step {steps}")),
    "Cached batches %s are unreadable": ("cache_damaged", lambda path, _: (
        f"could not read the saved simulations in {path}; simulating them again")),
    "Pool part %s is unreadable": ("cache_damaged", lambda path, _: (
        f"could not read the saved simulations in {path}; simulating them again")),
    "Checkpoint %s is unreadable": ("cache_damaged", lambda path, _: (
        f"could not read the unfinished fitting in {path}; starting it again")),
    "No frequency-change statistic": ("no_change_statistic", lambda: (
        "the check has no statistic for change between samples of microsatellites")),
    "Ignoring the cached model in %s": ("cache_damaged", lambda path, error: (
        f"could not read the saved model in {path} ({error})")),
    "Could not record the model in %s": ("cache_unwritable", lambda path, error: (
        f"the model in {path} can be used now but will not be reused ({error})")),
    "Could not remove %s from the cache": ("cache_unwritable", lambda path, error: (
        f"could not remove {path} from the cache ({error})")),
}  # fmt: skip

# Warnings that mean nothing to a user of the public functions, and why.
IGNORED = {
    "%d missing genotype(s) round to": "plan_model says it, if the rate is used",
    "Sample %d: dropping %d individual(s)": "filter_dataset says it",
    "%d missing genotype(s): the model was": "_estimate says it, unless they are very few",
    "Simulated %d loci to keep": "for one dataset of many; slow_simulation says if it matters",
    "Every locus has at most two alleles": "load_datasets stops at such data",
    "%d of %d loci are not in %s": "not used by the public functions",
    "No git commit available": "installed copies have none",
    "Training from a checkout with": "for research runs from a checkout",
    "%d chromosomes is outside": "for networks the public functions don't train",
    "Sample %d: %d individual(s) miss over": "for a missing-data model that is not offered",
    "%s = %.4g is outside the simulations": "check_data returns this as a table",
    "Training stream uses VALIDATION_SEED": "check_seed refuses that seed",
    "Replay after a resume": "a detail of resuming",
    "Could not save pool part %s": "another session has the simulations already",
    "Saving without the lock on %s": "a detail of saving",
    "Cannot deregister DataLoader workers": "a detail of stopping",
    "Skipping dataset %d of seed %d": "logged in another process; training goes on without it",
    "Could not read CPU model": "only a record of the computer",
    "Treating %d negative Ne value(s)": "the network never gives one",
    "No scorable results": "calibration always has results",
    "%d rows with no %s value left out": "not used by the public functions",
    "coverage_curve: dropped %d": "not used by the public functions",
}

_PROGRESS: dict[str, Callable[..., dict[str, Any]]] = {
    "No available trained models": lambda *args: {
        "stage": "simulating", "done": 0, "available": False,
        "differs": args[1] if args else None},
    "Fitting %s for design": lambda *_: {"stage": "simulating", "done": 0},
    "Simulated %s batch %d of": lambda data, batch, total: {
        "stage": "simulating", "done": batch, "total": total, "data": data},
    "Training %s: %d simulator": lambda *_: {"stage": "training", "done": 0},
    "Training step %d:": lambda step, elapsed: {
        "stage": "training", "done": step, "elapsed": elapsed},
    "Step %d: val loss": lambda step, loss, elapsed: {
        "stage": "training", "done": step, "loss": loss, "elapsed": elapsed},
    "Training stopped (%s)": lambda reason, steps, simulations, elapsed, loss, best: {
        "stage": "trained", "done": steps, "loss": loss, "elapsed": elapsed},
}  # fmt: skip

_INSIDE = {"neuralne", "logging", "contextlib"}
_LOGGERS = [
    f"neuralne.{name}"
    for name in (
        "cache", "datacheck", "estimators.npe", "io.describe", "io.genepop", "reuse",
        "simulate.wright_fisher", "train.fit", "train.loop",
    )
]  # fmt: skip


def warn(code: str, message: str) -> None:
    """Warn about the dataset being worked on.

    Args:
        code: The kind of warning.
        message: The explanation.
    """
    warning = NeWarning(code, message, _label.get(), _population.get())
    given = _given.get()
    if given is not None:
        if (code, str(warning)) in given:
            return
        given.add((code, str(warning)))
    # Not warnings.warn(), which by default gives the same warning from the same line only once in a
    # session: a second estimate would look as if it had no problems.
    frame = _caller()
    module = frame.f_globals.get("__name__", "")
    warnings.warn_explicit(warning, None, frame.f_code.co_filename, frame.f_lineno, module)


def _caller() -> FrameType:
    """Where this package was called from, for the line a warning shows.

    Returns:
        The nearest frame outside the package and the logging it listens to, or the outermost one.
    """
    frame = sys._getframe(1)
    while frame.f_back and frame.f_globals.get("__name__", "").partition(".")[0] in _INSIDE:
        frame = frame.f_back
    return frame


@contextmanager
def about(
    label: str, population: int | None = None, place: tuple[int, int] | None = None
) -> Iterator[None]:
    """Say which dataset the warnings and progress in this block are about.

    Args:
        label: The file or population.
        population: The population's number in its file, or None.
        place: Which dataset it is and how many there are; None leaves that as it was.

    Yields:
        Nothing.
    """
    token, number = _label.set(label), _population.set(population)
    before = _place.set(place or _place.get())
    try:
        yield
    finally:
        _label.reset(token)
        _population.reset(number)
        _place.reset(before)


@contextmanager
def listening(progress: Listener | None = None) -> Iterator[None]:
    """Turn the package's log messages in this block into warnings and progress.

    It changes the package's loggers while it lasts, so it is not for several threads at once.
    After `logging.disable()` there are no messages, and so no warnings or progress either.

    Args:
        progress: Called with each `Progress`; None if it isn't wanted.

    Yields:
        Nothing.
    """
    filters = []
    raised: list[NeWarning] = []
    for name in _LOGGERS:
        logger = logging.getLogger(name)
        watcher = _Watcher(logger.getEffectiveLevel(), progress, raised, logger.disabled)
        filters.append((logger, logger.level, watcher))
    wanted = logging.DEBUG if progress else logging.WARNING
    for logger, _, watcher in filters:
        logger.addFilter(watcher)
        logger.setLevel(min(watcher.level, wanted))
        # Setting up logging with dictConfig() or fileConfig() disables loggers made before.
        logger.disabled = False
    token = _given.set(set())
    try:
        yield
    finally:
        _given.reset(token)
        for logger, level, watcher in filters:
            logger.removeFilter(watcher)
            logger.setLevel(level)
            logger.disabled = watcher.silent
    if raised:
        raise raised[0]


class _Watcher(logging.Filter):
    """Sees each message of a logger, then lets through only what its user asked to log.

    A filter rather than a handler, so that lowering the logger's level to see progress does not
    fill the user's own log.
    """

    def __init__(
        self, level: int, progress: Listener | None, raised: list[NeWarning], silent: bool
    ) -> None:
        """Watch a logger.

        Args:
            level: The logger's own level.
            progress: Called with each `Progress`, or None.
            raised: Where to keep warnings that the user turned into errors. Raised at once, one
                would stop the copied code halfway, and lose a model that is about to be saved.
            silent: Whether the logger was disabled, so that nothing is let through.
        """
        super().__init__()
        self.level = level
        self.progress = progress
        self.raised = raised
        self.silent = silent

    def filter(self, record: logging.LogRecord) -> bool:
        """Pass a message on as a warning or progress.

        Args:
            record: The log message.

        Returns:
            Whether to log it too.
        """
        args = record.args if isinstance(record.args, tuple) else ()
        if record.levelno >= logging.WARNING:
            if found := _match(WARNINGS, record.msg):
                code, explain = found
                try:
                    warn(code, explain(*args))
                except NeWarning as error:
                    self.raised.append(error)
        elif self.progress and (read := _match(_PROGRESS, record.msg)):
            number, count = _place.get()
            self.progress(Progress(_label.get(), population=_population.get(), number=number,
                                   count=count, **read(*args)))  # fmt: skip
        return record.levelno >= self.level and not self.silent


def _match(table: dict[str, Any], text: object) -> Any:
    """The entry whose key starts a log message.

    Args:
        table: Entries by the start of the message.
        text: The message, before its values are filled in.

    Returns:
        The entry, or None.
    """
    return next((entry for start, entry in table.items() if str(text).startswith(start)), None)
