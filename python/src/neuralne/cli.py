"""The `neuralne` command: estimate, fit a model, check, simulate and look after the cache."""

import argparse
import inspect
import re
import sys
import warnings
from collections.abc import Sequence
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import neuralne
from neuralne.codes import MESSAGE_FORMAT

_STAGE_WORDS = {
    "checking": "checking",
    "simulating": "simulating",
    "training": "fitting an NPE model",
    "trained": "fitted an NPE model",
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: The arguments, by default those the program was started with.

    Returns:
        The exit status.
    """
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        # In a file or a pipe Windows uses an old encoding, and a name it lacks would be an error.
        sys.stdout.reconfigure(encoding="utf-8")
    arguments = sys.argv[1:] if argv is None else argv
    # The defaults are the functions' own, which take seconds to load.
    asks_for_help = not {"-h", "--help"}.isdisjoint(arguments)
    options = vars(_parser(asks_for_help).parse_args(arguments))
    command = options.pop("command")
    from neuralne import remote

    if argv is None:  # the program itself, not another one calling this function
        remote.interrupt_when_stopped()
    if command == "run":
        if options["stop_with_parent"]:
            remote.stop_with_parent()
        return remote.run(options["request"], options["result"])
    with warnings.catch_warnings():
        warnings.simplefilter("always", neuralne.NeWarning)
        warnings.showwarning = _show_warning
        try:
            COMMANDS[command](options)
            remote.stop_if_interrupted()
        except (ValueError, OSError) as error:
            message = _as_options(str(error))
            print(f"{_clear_line()}neuralne: {message}", file=sys.stderr)
            return 1
        except RuntimeError as error:
            from neuralne.events import WorkerStoppedError
            from neuralne.simulate.wright_fisher import SimulationError

            if not isinstance(error, SimulationError | WorkerStoppedError):
                raise
            message = _as_options(str(error))
            print(f"{_clear_line()}neuralne: {message}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print(f"{_clear_line()}neuralne: stopped", file=sys.stderr)
            return 130
    return 0


def _estimate(options: dict[str, Any]) -> None:
    """Print estimates.

    Args:
        options: Arguments of `estimate_ne`.
    """
    estimates = neuralne.estimate_ne(
        **_with_training(options), progress=partial(_show_progress, show_loss=False)
    )
    limits = [f"{end}_{100 * interval.level:g}"
              for interval in estimates[0].intervals for end in ("lower", "upper")]  # fmt: skip
    _show_reused([each.model for each in estimates], [each.label for each in estimates])
    print("\t".join(["dataset", "estimate", *limits, "model"]))
    for each in estimates:
        ends = [f"{end:.1f}" for i in each.intervals for end in (i.lower, i.upper)]
        print("\t".join([each.label, f"{each.estimate:.1f}", *ends, str(each.model.directory)]))


def _show_reused(models: Sequence[neuralne.NeModel], labels: Sequence[str]) -> None:
    """Say which models were already there, since the answer then comes at once.

    Args:
        models: The models used.
        labels: What each was used for.
    """
    for model, label in zip(models, labels, strict=True):
        if model.reused:
            print(f"neuralne: {label}: used a model already fitted", file=sys.stderr)


def _train(options: dict[str, Any]) -> None:
    """Print the folders of fitted models.

    Args:
        options: Arguments of `train_ne_model`.
    """
    for model in neuralne.train_ne_model(**_with_training(options), progress=_show_progress):
        print(model.directory)


def _check(options: dict[str, Any]) -> None:
    """Print the comparison of data and simulations.

    Args:
        options: Arguments of `check_data`.
    """
    print(neuralne.check_data(**options).to_csv(sep="\t", index=False, float_format="%.4g"), end="")


def _simulate(options: dict[str, Any]) -> None:
    """Write a simulated file and print the Ne asked for and realized.

    Args:
        options: Arguments of `simulate_pop`.
    """
    sizes = options.pop("sample_size")
    options["sample_size"] = sizes[0] if len(sizes) == 1 else sizes
    path = options.pop("path")
    simulated = neuralne.simulate_pop(**options)
    print("path\ttarget_ne\trealized_ne")
    print(f"{simulated.write_genepop(path)}\t{simulated.target_ne:g}\t{simulated.realized_ne:.1f}")


def _cache(options: dict[str, Any]) -> None:
    """Show or clear the cache.

    Args:
        options: `cache_dir`, and `clear`: the kinds of files to delete, or none for all.
    """
    from neuralne.cache import cache_root  # here, as loading pandas takes a moment

    folder = cache_root(options.get("cache_dir"))
    if "clear" in options:
        kinds = {"what": options["clear"]} if options["clear"] else {}
        print(f"freed {neuralne.clear_cache(folder, **kinds) / 1e6:.1f} MB")
        return
    models = neuralne.cached_models(folder)
    print(models.map(_as_text).to_csv(sep="\t", index=False), end="")
    print(f"folder: {folder}", file=sys.stderr)
    for kind, size in neuralne.cache_size(folder).items():
        print(f"{kind}: {size / 1e6:.1f} MB", file=sys.stderr)


def _as_text(cell: Any) -> Any:
    """A table's cell without Python's brackets.

    Args:
        cell: A value, or several.

    Returns:
        Several values with commas between them; any other as it is.
    """
    return ", ".join(map(str, cell)) if isinstance(cell, list | tuple) else cell


COMMANDS = {
    "estimate": _estimate,
    "train": _train,
    "check": _check,
    "simulate": _simulate,
    "cache": _cache,
}


# The options that belong to `TrainingOptions`.
TRAINING = ("network", "max_steps", "batch_size", "device", "resume")


def _with_training(options: dict[str, Any]) -> dict[str, Any]:
    """Gather the options that belong to `TrainingOptions`.

    Args:
        options: All the options given.

    Returns:
        The options, with those in one `training`.
    """
    names = [name for name in TRAINING if name in options]
    training = neuralne.TrainingOptions(**{name: options.pop(name) for name in names})
    return {**options, "training": training}


def _as_options(text: str) -> str:
    """A message with the settings it names written as this command's options.

    Args:
        text: The message.

    Returns:
        The message with, for example, "--max-sims" for "max_sims".
    """
    # Only names with an underscore: the others are ordinary words too.
    names = {*TRAINING, *inspect.signature(neuralne.estimate_ne).parameters,
             *inspect.signature(neuralne.simulate_pop).parameters}  # fmt: skip
    for name in names:
        if "_" in name:
            # Not in a path, such as "/data/sample_size/a.gen" or "sample_size.gen".
            alone = rf"(?<![\w/\\.-]){name}(?![\w/\\-]|\.\w)"
            text = re.sub(alone, f"--{name.replace('_', '-')}", text)
    # As the options have it, but not in a path or a name.
    return re.sub(r"(?<![\w/\\.'-])None(?![\w/\\'-]|\.\w)", "none", text)


def _clear_line() -> str:
    """What to print first so that a line does not run on from the progress line.

    Returns:
        The control characters, or "" if stderr is not a terminal.
    """
    return "\r\033[K" if sys.stderr.isatty() else ""


def _show_progress(progress: neuralne.Progress, show_loss: bool = True) -> None:
    """Keep one line on the terminal up to date, or in a log say when each stage starts.

    Args:
        progress: The progress.
        show_loss: Whether to show the validation loss. False while estimating, so that the
            loss is shown only when a model is fitted.

    Raises:
        KeyboardInterrupt: If the run was interrupted before.
    """
    from neuralne.remote import stop_if_interrupted  # already loaded, by `main`

    stop_if_interrupted()
    if progress.available is False:
        said = "No available trained models. Fitting an NPE model..."
        print(f"{_clear_line()}neuralne: {progress.label}: {said}", file=sys.stderr, flush=True)
        if not sys.stderr.isatty():
            return
    if not sys.stderr.isatty():
        first = not progress.done and progress.total is None
        if progress.stage == "trained" or first:
            word = _STAGE_WORDS[progress.stage]
            print(f"neuralne: {progress.label}: {word}", file=sys.stderr, flush=True)
        return
    word = _STAGE_WORDS[progress.stage]
    if progress.data:
        line = f"{progress.label}: {word} {progress.data} data, {progress.done}"
    else:
        line = f"{progress.label}: {word}, {progress.done}"
    line += f" of {progress.total} batches" if progress.total else ""
    if progress.elapsed is not None:
        line += f" steps, {progress.elapsed:.0f} s"
        if show_loss and progress.loss is not None:
            if progress.stage == "trained":  # the loss of the network kept, not the current one
                line += f", kept the best network, loss {progress.loss:.3f}"
            else:
                line += f", current loss {progress.loss:.3f}"
    end = "\n" if progress.stage == "trained" else ""
    print(f"{_clear_line()}{line}", end=end, file=sys.stderr, flush=True)


def _show_warning(message: Warning | str, *_: Any) -> None:
    """Print a warning without Python's file and line.

    Args:
        message: The warning.
    """
    print(f"{_clear_line()}neuralne: warning: {_as_options(str(message))}", file=sys.stderr)


def _number_or_word(text: str) -> int | str:
    """A whole number if the text is one, else the text.

    Args:
        text: An argument.

    Returns:
        The value.
    """
    return int(text) if text.isdecimal() else text


def _linkage(text: str) -> Any:
    """The value of --linkage.

    Args:
        text: "unlinked", a number, a range such as 8-30, or a file.

    Returns:
        The value `estimate_ne` takes.
    """
    low, dash, high = text.partition("-")
    if dash and low.isdecimal() and high.isdecimal():
        return int(low), int(high)
    return _number_or_word(text)


def _most(text: str) -> int | str | None:
    """The value of --max-sims.

    Args:
        text: A number, "auto" or "none".

    Returns:
        The value `estimate_ne` takes; None for no limit.
    """
    return None if text == "none" else _number_or_word(text)


def _limit(text: str) -> float | None:
    """The value of --max-time.

    Args:
        text: Seconds, or "none".

    Returns:
        Seconds; None for no limit.
    """
    return None if text == "none" else float(text)


def _show_defaults(command: argparse.ArgumentParser, *sources: Any) -> None:
    """Add the defaults to the help of a command's options.

    Args:
        command: The command.
        sources: The functions or classes that hold the defaults, under the options' names.
    """
    defaults = {name: parameter.default for source in sources
                for name, parameter in inspect.signature(source).parameters.items()}  # fmt: skip
    for action in command._actions:
        value = defaults.get(action.dest)
        # None means different things: the option's own help says what.
        if action.option_strings and action.nargs != 0 and value not in (None, inspect._empty):
            text = " ".join(map(str, value)) if isinstance(value, tuple) else value
            action.help += f" (default: {text})"


def _parser(with_defaults: bool = False) -> argparse.ArgumentParser:
    """Describe the command line.

    Args:
        with_defaults: Whether the options' help says what their defaults are.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="neuralne", description="Estimate effective population size (Ne) from genepop "
        "files. AI-written draft, awaiting review.")  # fmt: skip
    versions = f"{version('neuralne')} (message format {MESSAGE_FORMAT})"
    parser.add_argument("--version", action="version", version=versions)
    commands = parser.add_subparsers(dest="command", required=True)

    # Options that are not given are left out, so that the functions' own defaults apply.
    unset = {"argument_default": argparse.SUPPRESS}
    data = argparse.ArgumentParser(add_help=False, **unset)
    data.add_argument("files", nargs="+", type=Path, help="genepop files, before any options")
    data.add_argument("--generations", nargs="+", type=int, metavar="G",
                      help="when each sample was taken, in whole generations")  # fmt: skip
    data.add_argument("--markers", choices=("auto", "microsatellites", "snps"),
                      help="what the loci are; auto goes by the file, if it is clear")  # fmt: skip
    data.add_argument("--sampling", choices=("unknown", "I", "II"),
                      help="how samples over time were taken: I, those sampled could be among "
                      "the next generation's parents; II, they could not")  # fmt: skip
    data.add_argument("--missing-cutoff", type=float, metavar="F",
                      help="leave out individuals missing more than this fraction")  # fmt: skip
    data.add_argument("--missing-range", nargs=2, type=float, metavar=("LOW", "HIGH"),
                      help="rates of missing genotypes to fit over")  # fmt: skip
    data.add_argument("--linkage", type=_linkage,
                      help="unlinked, chromosomes (20 or 8-30), or a file with the columns "
                      "locus, chromosome and, if known, position in cM")  # fmt: skip
    data.add_argument("--prior", nargs=2, type=float, metavar=("LOW", "HIGH"),
                      help="smallest and largest Ne considered")  # fmt: skip
    data.add_argument("--maf", type=float, help="leave out loci with a rarer allele below this")
    data.add_argument("--founders", choices=("independent", "coalescent"),
                      help="how the founders' allele frequencies are simulated")  # fmt: skip
    data.add_argument("--seed", type=int, help="seed of the simulations")

    train = argparse.ArgumentParser(add_help=False, **unset)
    train.add_argument("--min-sample-size", type=_number_or_word, metavar="N",
                       help="smallest sample size to cover as well, or exact")  # fmt: skip
    train.add_argument("--max-sims", type=_most, metavar="N",
                       help="most datasets to simulate, auto or none")  # fmt: skip
    train.add_argument("--max-time", type=_limit, metavar="SECONDS",
                       help="longest fitting, not counting what is simulated first")  # fmt: skip
    train.add_argument("--max-steps", type=int, metavar="N", help="most fitting steps")
    train.add_argument("--batch-size", type=int, metavar="N",
                       help="simulated datasets for each fitting step")  # fmt: skip
    train.add_argument("--network", choices=("small", "default", "large"), help="network size")
    train.add_argument(
        "--device", help="cpu, cuda, mps, or one of several graphics cards, as cuda:1"
    )
    train.add_argument("--cores", type=int, metavar="N", help="processor cores to use")
    train.add_argument("--resume", action=argparse.BooleanOptionalAction,
                       help="continue an interrupted run that had the same settings, or start "
                       "afresh and keep nothing to continue from (default: --resume)")  # fmt: skip
    train.add_argument("--no-cache", dest="cache", action="store_false",
                       help="fit even if a model that suits the data is saved")  # fmt: skip
    train.add_argument("--cache-dir", type=Path, metavar="FOLDER", help="where models are kept")

    estimate = commands.add_parser("estimate", parents=[data, train], help="estimate Ne", **unset)
    estimate.add_argument("--ci", nargs="+", type=float, metavar="LEVEL",
                          help="levels of the credible intervals (default: 0.95)")  # fmt: skip
    estimate.add_argument("--model", nargs="+", type=Path, metavar="FOLDER",
                          help="fitted models to use")  # fmt: skip
    commands.add_parser(
        "train", parents=[data, train], help="fit an NPE model and keep it", **unset
    )
    check = commands.add_parser(
        "check", parents=[data], help="compare data with simulations", **unset
    )
    check.add_argument("-n", type=int, help="datasets to simulate (default: 200)")

    simulate = commands.add_parser("simulate", help="simulate a genepop file", **unset)
    simulate.add_argument("path", type=Path, help="file to write")
    simulate.add_argument("--ne", type=float, required=True, help="population size")
    simulate.add_argument("--sample-size", nargs="+", type=int, required=True, metavar="N",
                          help="individuals, one number for each sample over time")  # fmt: skip
    simulate.add_argument("--n-loci", type=int, required=True, metavar="N", help="loci")
    simulate.add_argument("--generations", nargs="+", type=int, metavar="G",
                          help="when each sample is taken")  # fmt: skip
    simulate.add_argument("--sampling", choices=("I", "II"), help="sampling plan")
    simulate.add_argument("--markers", choices=("snps", "microsatellites"),
                          help="what to simulate")  # fmt: skip
    simulate.add_argument("--missing-rate", type=float, metavar="F",
                          help="chance that a genotype is missing")  # fmt: skip
    simulate.add_argument("--linkage", type=_linkage, help="chromosome number or range")
    simulate.add_argument("--maf", type=float, help="lowest frequency of the rarer allele")
    simulate.add_argument("--seed", type=int, help="seed of the simulation")

    cache = commands.add_parser("cache", help="list or clear what is kept", **unset)
    cache.add_argument("--clear", nargs="*", metavar="KIND",
                       help="delete all, or only models, simulations or checkpoints")  # fmt: skip
    cache.add_argument("--cache-dir", type=Path, metavar="FOLDER", help="where it is kept")

    run = commands.add_parser("run", help="for other programs: carry out a JSON request")
    run.add_argument("request", type=Path, help="JSON file to read")
    run.add_argument("result", type=Path, help="JSON file to write")
    run.add_argument("--stop-with-parent", action="store_true",
                     help="end when stdin closes (it must be a pipe)")  # fmt: skip
    if with_defaults:
        # The commands share the options of `data` and `train`.
        _show_defaults(data, neuralne.estimate_ne)
        _show_defaults(train, neuralne.estimate_ne, neuralne.TrainingOptions)
        _show_defaults(simulate, neuralne.simulate_pop)
    return parser
