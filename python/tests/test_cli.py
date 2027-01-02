import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import neuralne
from neuralne import cli, remote
from neuralne.cli import main
from neuralne.codes import MESSAGE_FORMAT
from neuralne.events import WorkerStoppedError

QUICK = {"network": "small", "max_steps": 4, "eval_every": 2, "batch_size": 8,
         "n_validation": 8, "n_calibration": 8}  # fmt: skip


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cli")
    neuralne.simulate_pop(100, 10, 25).write_genepop(folder / "a.gen")
    return folder


def asked(function, **arguments):
    """A request as the R package writes one."""
    return {"format": MESSAGE_FORMAT, "caller": "NeuralNe 0.0.1", "function": function,
            "arguments": arguments}  # fmt: skip


def ask(folder, capsys, function, **arguments):
    """Run a request, giving the exit status, the result and the lines sent meanwhile."""
    request, result = folder / "request.json", folder / "result.json"
    request.write_text(json.dumps(asked(function, **arguments)))
    status = main(["run", str(request), str(result)])
    lines = [line for line in capsys.readouterr().out.splitlines() if line]
    assert all(line.startswith(remote.PREFIX) for line in lines)
    sent = [json.loads(line.removeprefix(remote.PREFIX)) for line in lines]
    return status, json.loads(result.read_text()), sent


def test_an_estimate_by_request(folder, capsys, monkeypatch):
    monkeypatch.setattr("neuralne.api.CHECK_DATASETS", 10)
    status, answer, sent = ask(folder, capsys, "estimate_ne", files=[str(folder / "a.gen")],
                               ci=[0.5, 0.9], prior=[10, 1000], training=QUICK, cores=1, check=True,
                               cache_dir=str(folder / "cache"))  # fmt: skip
    assert (status, answer["ok"]) == (0, True)
    (estimate,) = answer["value"]
    (direct,) = neuralne.estimate_ne(folder / "a.gen", model=estimate["model"]["directory"],
                                     ci=(0.5, 0.9))  # fmt: skip
    assert estimate["estimate"] == direct.estimate
    assert estimate["intervals"][1] == {
        "level": 0.9, "lower": direct.intervals[1].lower, "upper": direct.intervals[1].upper
    }  # fmt: skip
    model = estimate["model"]
    assert set(model) == {"directory", "reused", "settings", "calibration", "history",
                          "kept_step", "stop_reason"}  # fmt: skip
    assert model["kept_step"] in model["history"]["step"]
    assert model["settings"]["prior"] == [10.0, 1000.0]
    assert estimate["files"] == [str(folder / "a.gen")]
    assert estimate["checks"]["statistic"][0] == "he"
    assert len(estimate["checks"]["observed"]) == len(estimate["checks"]["statistic"])
    steps = [e["done"] for e in sent if e["event"] == "progress" and e["stage"] == "training"]
    assert steps == [0, 2, 4]
    codes = {e["code"]: e for e in sent if e["event"] == "warning"}
    assert codes["training_cut_short"]["label"] == "a.gen"
    assert {e["population"] for e in sent} == {1}
    told = [{k: v for k, v in e.items() if k != "event"} for e in sent if e["event"] == "warning"]
    assert answer["warnings"] == told
    assert (answer["format"], answer["version"]) == (1, neuralne.__version__)


@pytest.mark.parametrize(
    ("number", "older", "fix"),
    [
        (0, "NeuralNe 0.0.1 (message format 0) is older than the Python", "update the R package"),
        (2, "neuralne {} (message format 1) is older than NeuralNe 0.0.1 (message format 2)",
         "run install_neuralne() in R"),
    ],
)  # fmt: skip
def test_another_message_format_stops_before_any_work(folder, monkeypatch, number, older, fix):
    monkeypatch.setattr(neuralne, "cache_size", None, raising=False)  # calling it would fail
    request, result = folder / "other-format.json", folder / "other-format-result.json"
    # Refused for its format though the function is unknown too: another format may have new ones.
    for function in ("cache_size", "new_in_that_format"):
        request.write_text(json.dumps({**asked(function), "format": number}))
        assert main(["run", str(request), str(result)]) == 1
        answer = json.loads(result.read_text())
        assert (answer["error"]["code"], answer["format"]) == ("version_mismatch", 1)
        assert older.format(neuralne.__version__) in answer["error"]["message"]
        assert fix in answer["error"]["message"]


@pytest.mark.parametrize("number", [None, "1", [1], True, 1.5])
def test_a_request_must_say_its_format(folder, number):
    request, result = folder / "no-format.json", folder / "no-format-result.json"
    request.write_text(json.dumps({**asked("cache_size"), "format": number}))
    assert main(["run", str(request), str(result)]) == 1
    error = json.loads(result.read_text())["error"]
    assert error["code"] == "invalid_input"
    assert error["message"].endswith(f"number of its message format, got {number!r}")


def test_a_whole_number_may_have_a_decimal_point(folder, monkeypatch):
    """As some JSON writers give it."""
    monkeypatch.setattr(neuralne, "cache_size", lambda: {}, raising=False)
    request, result = folder / "float.json", folder / "float-result.json"
    request.write_text(json.dumps({**asked("cache_size"), "format": 1.0}))
    assert main(["run", str(request), str(result)]) == 0


def test_an_unknown_argument_names_both_versions(folder, capsys):
    """An older or newer package with the same format may be the reason."""
    message = ask(folder, capsys, "cache_size", speed=9)[1]["error"]["message"]
    assert f"'speed' (from NeuralNe 0.0.1 to neuralne {neuralne.__version__})" in message


def test_the_version_comes_with_the_message_format(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out == f"{neuralne.__version__} (message format 1)\n"


def test_every_error_code_is_published():
    assert {code for _, code in remote.ERRORS} | {"internal"} == set(neuralne.ERROR_CODES)


@pytest.mark.parametrize(
    ("function", "arguments", "code", "message"),
    [
        ("estimate_ne", {"files": "nowhere.gen"}, "file_not_found", "nowhere.gen"),
        ("estimate_ne", {"files": "a.gen", "ci": 95}, "invalid_input", "ci must be between"),
        ("estimate_ne", {"file": "a.gen"}, "invalid_input", "unexpected keyword argument|missing"),
        ("train_ne_model", {"files": "a", "training": {"speed": 9}}, "invalid_input", "speed"),
        ("train_ne_model", {"files": "a", "training": [1]}, "invalid_input", "mapping"),
        ("estimate_ne", {"files": 5}, "invalid_input", "files must be"),
        ("estimate_ne", {"files": None}, "invalid_input", "files must be"),
        ("estimate_ne", {"files": "a.gen", "cache": "yes"}, "invalid_input", "cache must be"),
        ("check_data", {"files": "a.gen", "n": 0}, "invalid_input", "n must be"),
        ("eval", {}, "invalid_input", "no function 'eval'"),
    ],
)
def test_errors_have_codes(folder, capsys, function, arguments, code, message):
    status, answer, _ = ask(folder, capsys, function, **arguments)
    assert (status, answer["ok"], answer["error"]["code"]) == (1, False, code)
    assert any(part in answer["error"]["message"] for part in message.split("|"))


@pytest.mark.parametrize(
    ("error", "code", "status"),
    [
        (KeyboardInterrupt(), "interrupted", 130),
        (remote.SimulationError("x"), "simulation_failed", 1),
        (MemoryError(), "out_of_memory", 1),
        (WorkerStoppedError("x"), "worker_stopped", 1),
        (RuntimeError("odd"), "internal", 1),
    ],
)
def test_other_errors_have_codes(folder, capsys, monkeypatch, error, code, status):
    def fails(**_):
        raise error

    monkeypatch.setattr(neuralne, "cache_size", fails, raising=False)
    got, answer, _ = ask(folder, capsys, "cache_size")
    assert (got, answer["error"]["code"]) == (status, code)


def test_simulating_and_the_cache_by_request(folder, capsys):
    _, answer, _ = ask(folder, capsys, "simulate_pop", ne=60, sample_size=[5, 6], n_loci=7,
                       generations=[0, 2])  # fmt: skip
    simulated = answer["value"]
    assert [np.shape(p) for p in simulated["genotypes"]] == [(5, 7, 2), (6, 7, 2)]
    assert simulated["path"] is None
    empty = str(folder / "empty")
    assert ask(folder, capsys, "cached_models", cache_dir=empty)[1]["value"]["directory"] == []
    assert ask(folder, capsys, "clear_cache", cache_dir=empty)[1]["value"] == 0


def test_a_request_that_makes_no_sense(folder, capsys):
    request, result = folder / "odd.json", folder / "odd-result.json"
    not_named = json.dumps({**asked("cache_size"), "arguments": 5})
    nothing = json.dumps({**asked(None), "arguments": None})
    for text in ("[]", "{}", not_named, nothing, "{"):
        request.write_text(text)
        assert main(["run", str(request), str(result)]) == 1
        assert json.loads(result.read_text())["error"]["code"] == "invalid_input"
    assert main(["run", str(request), str(folder / "nowhere" / "result.json")]) == 1
    assert "can't write the result" in capsys.readouterr().err


def test_a_result_is_only_ever_this_runs_own_and_whole(folder, monkeypatch):
    request, result = folder / "own.json", folder / "own-result.json"
    request.write_text(json.dumps(asked("cache_size")))
    result.write_text("an old result")

    def cache_size():
        assert not result.exists()  # the old one is gone before the work starts
        return {}

    def replace(draft, target):
        written = json.loads(draft.read_text())
        assert (written["ok"], written["value"], written["warnings"]) == (True, {}, [])
        assert not target.exists()  # so what appears there is complete
        return renames(draft, target)

    renames = Path.replace
    monkeypatch.setattr(neuralne, "cache_size", cache_size, raising=False)
    monkeypatch.setattr(Path, "replace", replace)
    assert main(["run", str(request), str(result)]) == 0
    assert json.loads(result.read_text())["ok"]


def test_other_packages_warnings_stay_out_of_the_callers_lines(folder, capsys, monkeypatch):
    def cache_size():
        warnings.warn("from elsewhere", UserWarning, stacklevel=1)

    monkeypatch.setattr(neuralne, "cache_size", cache_size, raising=False)
    request = folder / "other.json"
    request.write_text(json.dumps(asked("cache_size")))
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        assert main(["run", str(request), str(folder / "other-result.json")]) == 0
    shown = capsys.readouterr()
    assert "from elsewhere" in shown.err
    assert shown.out == ""


def test_a_name_the_systems_encoding_lacks_is_printed(folder):
    """Regression: on Windows, output to a file failed on it, and the result was lost."""
    path = folder / "ł.gen"
    command = [sys.executable, "-m", "neuralne", "simulate", path, "--ne", "50",
               "--sample-size", "5", "--n-loci", "6"]  # fmt: skip
    done = subprocess.run(command, capture_output=True, check=True,
                          env={**os.environ, "PYTHONIOENCODING": "cp1252"})  # fmt: skip
    assert "ł.gen" in done.stdout.decode("utf-8")


def test_options_reach_the_function_as_it_takes_them(folder, monkeypatch):
    given = {}
    monkeypatch.setattr(neuralne, "train_ne_model", lambda **o: given.update(o) or [],
                        raising=False)  # fmt: skip
    assert main(["train", "a.gen", "--max-sims", "none", "--max-time", "none", "--no-cache",
                 "--founders", "coalescent"]) == 0  # fmt: skip
    del given["progress"], given["training"]
    assert given == {"files": [Path("a.gen")], "max_sims": None, "max_time": None,
                     "cache": False, "founders": "coalescent"}  # fmt: skip
    given.clear()
    assert main(["train", "a.gen", "--max-sims", "500", "--markers", "snps"]) == 0
    assert set(given) == {"files", "markers", "max_sims", "progress", "training"}
    assert (given["max_sims"], given["markers"]) == (500, "snps")
    for options, expected in (
        ([], neuralne.TrainingOptions()),
        (
            ["--no-resume", "--batch-size", "32"],
            neuralne.TrainingOptions(batch_size=32, resume=False),
        ),
        (["--resume"], neuralne.TrainingOptions(resume=True)),
    ):
        assert main(["train", "a.gen", *options]) == 0
        assert given["training"] == expected


def test_a_wrong_batch_size_is_named_as_the_option(folder, capsys):
    assert main(["train", str(folder / "a.gen"), "--batch-size", "0"]) == 1
    assert "--batch-size must be" in capsys.readouterr().err


def test_plain_values():
    table = pd.DataFrame({"x": [1.0, np.nan], "y": ["a", "b"]})
    assert remote.plain(table) == {"x": [1.0, "NaN"], "y": ["a", "b"]}
    assert remote.plain((np.float64("inf"), -np.inf, np.int64(3), np.bool_(True), None)) == [
        "Inf", "-Inf", 3, True, None]  # fmt: skip
    with pytest.raises(TypeError, match="a set can't be passed on"):
        remote.plain({1})


def test_estimate_on_the_command_line(folder, capsys):
    shared = ["--max-steps", "3", "--network", "small", "--cache-dir", str(folder / "cli-cache"),
              "--prior", "10", "900", "--linkage", "unlinked", "--cores", "1"]  # fmt: skip
    assert main(["train", str(folder / "a.gen"), *shared]) == 0
    shown = capsys.readouterr()
    directory = shown.out.strip()
    # In a log, a line for each stage.
    said = [line.removeprefix("neuralne: a.gen: ") for line in shown.err.splitlines()]
    assert [
        line
        for line in said
        if line in ("simulating", "fitting an NPE model", "fitted an NPE model")
    ] == ["simulating", "fitting an NPE model", "fitted an NPE model"]
    assert main(["estimate", str(folder / "a.gen"), "--ci", "0.5", "0.95", *shared]) == 0
    shown = capsys.readouterr()
    assert "neuralne: a.gen: used a model already fitted" in shown.err
    header, row = (line.split("\t") for line in shown.out.splitlines())
    assert header == [
        "dataset",
        "estimate",
        "lower_50",
        "upper_50",
        "lower_95",
        "upper_95",
        "model",
    ]
    (direct,) = neuralne.estimate_ne(folder / "a.gen", model=directory)
    assert (row[0], row[1], row[-1]) == ("a.gen", f"{direct.estimate:.1f}", directory)
    assert float(row[4]) < float(row[2]) < float(row[1]) < float(row[3]) < float(row[5])
    assert main(["cache", "--cache-dir", str(folder / "cli-cache")]) == 0
    shown = capsys.readouterr()
    assert f"folder: {(folder / 'cli-cache').resolve()}\n" in shown.err
    names, kept = (line.split("\t") for line in shown.out.splitlines())
    kept = dict(zip(names, kept, strict=True))
    assert (kept["directory"], kept["sample_sizes"]) == (directory, "10")
    assert kept["prior"] == "10.0, 900.0"
    assert main(["cache", "--clear", "--cache-dir", str(folder / "cli-cache")]) == 0
    assert "freed" in capsys.readouterr().out
    assert neuralne.cached_models(folder / "cli-cache").empty


def test_simulate_and_check_on_the_command_line(folder, capsys):
    path = str(folder / "sim.gen")
    assert main(["simulate", path, "--ne", "50", "--sample-size", "6", "--n-loci", "12",
                 "--linkage", "2-4"]) == 0  # fmt: skip
    header, row = (line.split("\t") for line in capsys.readouterr().out.splitlines())
    assert (header, row[:2]) == (["path", "target_ne", "realized_ne"], [path, "50"])
    assert 20 < float(row[2]) < 120
    assert main(["simulate", path, "--ne", "50", "--sample-size", "6", "--n-loci", "12",
                 "--markers", "microsatellites"]) == 0  # fmt: skip
    assert "[microsatellites]" in Path(path).read_text()
    assert main(["simulate", path, "--ne", "50", "--sample-size", "6", "--n-loci", "12"]) == 0
    capsys.readouterr()
    assert main(["check", path, "-n", "20"]) == 0
    assert capsys.readouterr().out.startswith("dataset\tpopulation\tstatistic\t")


def test_warnings_and_failed_simulations_are_one_line(folder, capsys, monkeypatch):
    def fails(**_):
        warnings.warn(neuralne.NeWarning("a_code", "look out", "a.gen"), stacklevel=1)
        raise remote.SimulationError("no luck")

    monkeypatch.setattr(neuralne, "simulate_pop", fails, raising=False)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    assert main(["simulate", "x", "--ne", "5", "--sample-size", "3", "--n-loci", "2"]) == 1
    clear = "\r\033[K"
    assert capsys.readouterr().err == (
        f"{clear}neuralne: warning: a.gen: look out\n{clear}neuralne: no luck\n"
    )


def test_command_line_errors_are_one_line(folder, capsys):
    assert main(["estimate", str(folder)]) == 1
    assert capsys.readouterr().err == f"neuralne: {folder} is a folder, not a file\n"
    assert main(["train", str(folder / "a.gen"), "--device", "tpu"]) == 1
    assert capsys.readouterr().err.startswith("neuralne: device must be 'cpu'")
    assert main(["estimate", str(folder / "a.gen"), "--ci", "95"]) == 1
    assert capsys.readouterr().err.startswith("neuralne: ci must be between 0 and 1")
    assert main(["estimate", str(folder / "a.gen"), "--max-sims", "0"]) == 1
    assert capsys.readouterr().err.startswith("neuralne: --max-sims must be a whole number")
    with pytest.raises(SystemExit):
        main(["estimate"])


def test_only_settings_are_written_as_options():
    message = "sample_size must be 2: see /data/sample_size/a.gen, sample_size.gen and max_sims."
    expected = "--sample-size must be 2: see /data/sample_size/a.gen, sample_size.gen and"
    assert cli._as_options(message) == f"{expected} --max-sims."
    named = "there is no file /data/None/a.gen, None.gen or 'None': set maf to None."
    assert cli._as_options(named) == named.replace("to None", "to none")


def test_a_stopped_process_is_an_error_not_a_traceback(folder, capsys, monkeypatch):
    def stopped(**options):
        raise WorkerStoppedError("a process stopped")

    monkeypatch.setattr("neuralne.train_ne_model", stopped, raising=False)
    assert main(["train", str(folder / "a.gen")]) == 1
    assert capsys.readouterr().err == "neuralne: a process stopped\n"


def test_help_says_what_the_defaults_are(capsys):
    for command, said in (
        (
            "estimate",
            ("10 2000", "0.95", "3600", "default: default", "exact", "64", "default: --resume"),
        ),
        ("check", ("200", "10 2000")),
        ("simulate", ("unlinked", "snps")),
    ):
        with pytest.raises(SystemExit):
            main([command, "--help"])
        shown = " ".join(capsys.readouterr().out.split())
        for value in said:
            assert f"default: {value.removeprefix('default: ')})" in shown


@pytest.mark.skipif(sys.platform == "win32", reason="processx ends the process on Windows")
@pytest.mark.parametrize(
    "linkage, line", [("unlinked", '"stage": "training"'), (3, '"total": 1250')]
)
@pytest.mark.parametrize(("way", "status"), [("caller gone", 3), ("terminated", 130)])
def test_stopping_leaves_no_process_behind(folder, linkage, line, way, status):
    request, result = folder / "long.json", folder / "long-result.json"
    training = {**QUICK, "max_steps": None, "patience": 10**9}
    arguments = {"files": str(folder / "a.gen"), "training": training, "linkage": linkage,
                 "cache_dir": str(folder / f"long-{linkage}-{status}")}  # fmt: skip
    request.write_text(json.dumps(asked("train_ne_model", **arguments)))
    command = [sys.executable, "-m", "neuralne", "run", request, result, "--stop-with-parent"]
    # In a session of its own, whose number then finds the workers too.
    with (folder / "long-errors.txt").open("w+") as errors, \
         subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                          text=True, start_new_session=True,
                          env=os.environ | {"PYTHONFAULTHANDLER": "1"}) as process:  # fmt: skip
        try:
            while line not in process.stdout.readline():
                assert process.poll() is None
            process.stdin.close() if way == "caller gone" else process.terminate()
            try:
                assert process.wait(timeout=30) == status
            except subprocess.TimeoutExpired:
                process.send_signal(signal.SIGABRT)  # Python then writes what it was doing
                process.wait(timeout=10)
                errors.seek(0)
                pytest.fail(f"still running after 30 s:\n{errors.read()}")
            assert _all_gone(process.pid, seconds=10)
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
    if way == "terminated":
        assert json.loads(result.read_text())["error"]["code"] == "interrupted"
    else:
        assert not result.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="processx ends the process on Windows")
def test_workers_end_with_the_caller(tmp_path):
    """A worker that never looks up from its work, as one does in a long simulation."""
    script = tmp_path / "busy.py"
    script.write_text(
        "import multiprocessing, time\n"
        "from neuralne.remote import stop_with_parent\n"
        "if __name__ == '__main__':\n"
        "    stop_with_parent()\n"
        "    multiprocessing.Process(target=time.sleep, args=(60,)).start()\n"
        "    print('started', flush=True)\n"
        "    time.sleep(60)\n"
    )
    with subprocess.Popen([sys.executable, script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, start_new_session=True) as process:  # fmt: skip
        try:
            assert process.stdout.readline() == "started\n"
            process.stdin.close()
            assert process.wait(timeout=30) == 3
            assert _all_gone(process.pid, seconds=10)
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform == "win32", reason="processx ends the process on Windows")
def test_a_worker_that_is_just_starting_ends_with_the_caller(tmp_path):
    """Regression: only workers whose start was complete were stopped."""
    script = tmp_path / "starting.py"
    script.write_text(
        "import multiprocessing, time\n"
        "from multiprocessing.popen_spawn_posix import Popen\n"
        "from neuralne.remote import stop_with_parent\n"
        "launch = Popen._launch\n"
        "def slowly(self, process):\n"
        "    launch(self, process)\n"
        "    print('starting', flush=True)\n"
        "    time.sleep(2)\n"
        "if __name__ == '__main__':\n"
        "    stop_with_parent()\n"
        "    Popen._launch = slowly\n"
        "    spawn = multiprocessing.get_context('spawn')\n"
        "    spawn.Process(target=time.sleep, args=(60,)).start()\n"
        "    time.sleep(60)\n"
    )
    with subprocess.Popen([sys.executable, script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, start_new_session=True) as process:  # fmt: skip
        try:
            assert process.stdout.readline() == "starting\n"
            process.stdin.close()
            assert process.wait(timeout=30) == 3
            assert _all_gone(process.pid, seconds=10)
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows can't fork")
def test_a_forked_worker_can_start_workers(tmp_path):
    """Regression: it inherited a lock that was never released, and hung."""
    script = tmp_path / "forking.py"
    script.write_text(
        "import multiprocessing\n"
        "from neuralne.remote import stop_with_parent\n"
        "fork = multiprocessing.get_context('fork')\n"
        "def nested():\n"
        "    inner = fork.Process(target=print, args=('inner',))\n"
        "    inner.start()\n"
        "    inner.join()\n"
        "if __name__ == '__main__':\n"
        "    stop_with_parent()\n"
        "    outer = fork.Process(target=nested)\n"
        "    outer.start()\n"
        "    outer.join(20)\n"
        "    outer.kill()\n"
    )
    with subprocess.Popen([sys.executable, script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as process:  # fmt: skip
        assert process.stdout.read() == "inner\n"


def _all_gone(group: int, seconds: float) -> bool:
    """Whether every process of a group ends within some seconds."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # macOS, for one that has ended but is not yet cleared away
            pass
        time.sleep(0.1)
    return False


def test_read_genepop_by_request(folder, capsys):
    status, answer, _ = ask(folder, capsys, "read_genepop", path=str(folder / "a.gen"))
    assert (status, answer["ok"]) == (0, True)
    direct = neuralne.read_genepop(folder / "a.gen")
    assert answer["value"]["genotypes"] == [sample.tolist() for sample in direct.genotypes]
    assert answer["value"]["loci"] == list(direct.loci)
    assert set(answer["value"]) == {"genotypes", "individuals", "loci", "markers", "generations",
                                    "path"}  # fmt: skip


def test_a_log_says_once_why_no_trained_model_fits(capsys):
    for event in (
        neuralne.Progress("a.gen", "simulating", 0, available=False, differs="prior, linkage"),
        neuralne.Progress("a.gen", "simulating", 0, available=False),
        neuralne.Progress("a.gen", "simulating", 0),
    ):
        cli._show_progress(event)
    assert capsys.readouterr().err.splitlines() == [
        "neuralne: a.gen: No available trained models. Fitting an NPE model...",
        "neuralne: a.gen: No available trained models. Fitting an NPE model...",
        "neuralne: a.gen: simulating",
    ]


def test_progress_on_a_terminal_names_the_set_and_may_hide_the_loss(capsys, monkeypatch):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    clear = "\r\033[K"
    events = [
        neuralne.Progress("a.gen", "simulating", 3, total=16, data="validation"),
        neuralne.Progress("a.gen", "training", 20, elapsed=4.2, loss=-0.5),
        neuralne.Progress("a.gen", "trained", 20, elapsed=4.2, loss=-0.6),
    ]
    cli._show_progress(events[0])
    cli._show_progress(events[1])
    cli._show_progress(events[1], show_loss=False)
    cli._show_progress(events[2])
    assert capsys.readouterr().err == (
        f"{clear}a.gen: simulating validation data, 3 of 16 batches"
        f"{clear}a.gen: fitting an NPE model, 20 steps, 4 s, current loss -0.500"
        f"{clear}a.gen: fitting an NPE model, 20 steps, 4 s"
        f"{clear}a.gen: fitted an NPE model, 20 steps, 4 s, kept the best network, loss -0.600\n"
    )


def test_no_available_models_on_a_terminal(capsys, monkeypatch):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    clear = "\r\033[K"
    cli._show_progress(
        neuralne.Progress("a.gen", "simulating", 0, available=False, differs="prior")
    )
    assert capsys.readouterr().err == (
        f"{clear}neuralne: a.gen: No available trained models. Fitting an NPE model...\n"
        f"{clear}a.gen: simulating, 0"
    )


def test_estimate_on_the_command_line_shows_no_loss(folder, capsys, monkeypatch):
    captured = []

    def spy(**options):
        captured.append(options["progress"])
        options["progress"](neuralne.Progress("a.gen", "training", 20, elapsed=4.2, loss=-0.5))
        raise KeyboardInterrupt

    monkeypatch.setattr(neuralne, "estimate_ne", spy)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    assert main(["estimate", str(folder / "a.gen")]) == 130
    assert "current loss" not in capsys.readouterr().err
    assert captured


def test_a_genepop_file_is_written_by_request(folder, capsys):
    path = str(folder / "written.gen")
    samples = {"genotypes": [[[[1, 2], [0, 0]], [[3, 120], [7, 7]]], [[[2, 2], [1, 3]]]],
               "individuals": [["i1", "i2"], ["i3"]], "loci": ["x", "y"],
               "markers": "microsatellites"}  # fmt: skip
    status, answer, _ = ask(folder, capsys, "write_genepop", path=path, **samples)
    assert (status, answer["value"]) == (0, path)
    back = ask(folder, capsys, "read_genepop", path=path)[1]["value"]
    assert {name: back[name] for name in samples} == samples


def test_uneven_genotypes_are_refused_in_plain_words(folder, capsys):
    status, answer, _ = ask(folder, capsys, "write_genepop", path=str(folder / "uneven.gen"),
                            genotypes=[[[[1, 1], [1]]]], individuals=[["i"]], loci=["x", "y"],
                            markers="snps")  # fmt: skip
    assert (status, answer["error"]["code"]) == (1, "invalid_input")
    assert answer["error"]["message"] == "each individual must have two alleles at every locus"


def test_a_model_is_loaded_by_request(folder, capsys, tmp_path):
    (trained,) = ask(folder, capsys, "train_ne_model", files=[str(folder / "a.gen")], cores=1,
                     training=QUICK, cache_dir=str(tmp_path))[1]["value"]  # fmt: skip
    loaded = ask(folder, capsys, "load_model", directory=trained["directory"])[1]["value"]
    assert loaded == {**trained, "reused": True}
    record = Path(trained["directory"]) / "meta.json"
    meta = json.loads(record.read_text())
    record.write_text(json.dumps({**meta, "calibration": {}}))
    error = ask(folder, capsys, "load_model", directory=trained["directory"])[1]["error"]
    assert (error["code"], "fit it again" in error["message"]) == ("invalid_input", True)
    error = ask(folder, capsys, "load_model", directory=str(tmp_path / "none"))[1]["error"]
    assert error["code"] == "file_not_found"


def test_one_kind_of_file_is_cleared_on_the_command_line(tmp_path, monkeypatch, capsys):
    asked_for = []
    monkeypatch.setattr(
        neuralne, "clear_cache", lambda *a, **k: asked_for.append((a, k)) or 2e6, raising=False
    )
    where = ["--cache-dir", str(tmp_path)]
    assert main(["cache", "--clear", "simulations", "checkpoints", *where]) == 0
    assert main(["cache", "--clear", *where]) == 0
    assert asked_for == [((tmp_path,), {"what": ["simulations", "checkpoints"]}), ((tmp_path,), {})]
    assert capsys.readouterr().out == "freed 2.0 MB\n" * 2


def test_a_wrong_time_limit_is_explained_in_the_options_own_words(folder, capsys):
    assert main(["estimate", str(folder / "a.gen"), "--max-time", "0"]) == 1
    message = capsys.readouterr().err
    assert "--max-time" in message
    assert "none" in message
    assert "None" not in message
