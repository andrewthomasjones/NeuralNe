import ast
import logging
import warnings
from pathlib import Path

import numpy as np
import pytest

import neuralne
from neuralne import events
from neuralne.io import from_alleles, from_counts, read_genepop, write_genepop

SOURCE = Path(neuralne.__file__).parent


def warning_formats():
    """The start of every logger.warning in the package, with the module it is in."""
    for path in sorted(SOURCE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "logger.warning":
                module = ".".join(path.relative_to(SOURCE).with_suffix("").parts)
                yield module, ast.literal_eval(node.args[0]), len(node.args) - 1


def test_every_logged_warning_is_handled_or_ignored():
    found = list(warning_formats())
    assert len(found) > 25
    for module, text, _ in found:
        starts = [s for s in (*events.WARNINGS, *events.IGNORED) if text.startswith(s)]
        assert len(starts) == 1, f"{module}: {text!r} matches {starts}"
        if starts[0] in events.WARNINGS:
            assert f"neuralne.{module}" in events._LOGGERS, module
    unused = [s for s in (*events.WARNINGS, *events.IGNORED)
              if not any(text.startswith(s) for _, text, _ in found)]  # fmt: skip
    assert unused == []


def test_every_explanation_takes_the_values_logged():
    numbers = (3, 7, 60.0, "x", "y", 6)
    for module, text, n_values in warning_formats():
        entry = events._match(events.WARNINGS, text)
        if entry:
            code, explain = entry
            message = explain(*numbers[:n_values])
            assert code.isidentifier(), module
            assert "--" not in message, message


def caught(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = call(*args, **kwargs)
    return out, [w.message for w in seen if isinstance(w.message, neuralne.NeWarning)]


@pytest.fixture
def quick():
    return neuralne.TrainingOptions(
        network="small", max_steps=4, eval_every=2, batch_size=8, n_validation=8, n_calibration=8
    )


def test_warnings_and_progress_of_an_estimate(tmp_path, quick):
    counts = np.random.default_rng(1).integers(0, 3, (10, 30)).astype(np.int8)
    counts[:, 0] = 0  # no variation
    counts[3, :20] = -1
    path = write_genepop(tmp_path / "a.gen", from_counts([counts]))
    seen = []
    _, found = caught(neuralne.estimate_ne, path, training=quick, cache_dir=tmp_path,
                      progress=seen.append)  # fmt: skip
    by_code = {w.code: w for w in found}
    assert len(by_code) == len(found)  # each said once
    assert {"individuals_dropped", "loci_dropped", "training_cut_short"} <= set(by_code)
    assert str(by_code["individuals_dropped"]) == (
        "a.gen: left out 1 individual of sample 1, missing over 50% of their loci: s1_4 66%"
    )
    assert by_code["loci_dropped"].label == "a.gen"
    assert by_code["loci_dropped"].message.startswith("left out 1 locus with no variation")
    assert "max_steps" in by_code["training_cut_short"].message
    training = [p for p in seen if p.stage != "simulating"]
    assert [(p.stage, p.done) for p in training] == [
        ("training", 0), ("training", 2), ("training", 4), ("trained", 4)]  # fmt: skip
    assert training[1].elapsed > 0
    assert np.isfinite(training[1].loss)
    assert {p.label for p in seen} == {"a.gen"}


def test_progress_of_simulating_first(tmp_path, quick, monkeypatch):
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)
    codes = np.random.default_rng(3).integers(100, 104, (6, 4, 2))
    path = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    seen = []
    caught(neuralne.train_ne_model, path, training=quick, cache_dir=tmp_path,
           progress=seen.append)  # fmt: skip
    simulating = [p for p in seen if p.stage == "simulating" and p.total]
    assert simulating[-1].done == simulating[-1].total == 2  # 16 datasets, 8 to a batch


def test_the_users_own_log_is_left_as_it_was(tmp_path, quick, caplog):
    path = neuralne.simulate_genepop(80, 8, 20, path=tmp_path / "a.gen").path
    logger = logging.getLogger("neuralne.train.loop")
    before = (logger.level, list(logger.filters))
    with caplog.at_level(logging.WARNING):
        caught(neuralne.train_ne_model, path, training=quick, cache_dir=tmp_path,
               progress=lambda _: None)  # fmt: skip
    assert not [r for r in caplog.records if r.levelno < logging.WARNING]
    assert (logger.level, logger.filters) == before


def test_low_diversity_microsatellites_are_pointed_out(tmp_path):
    codes = np.random.default_rng(3).integers(100, 102, (8, 6, 2))
    path = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    _, found = caught(neuralne.check_data, path, n=10)
    assert [(w.code, w.label) for w in found if w.code.startswith("maybe")] == [
        ("maybe_microsatellites", "m.gen")
    ]
    assert "up to 101" in found[0].message


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_accented_names_are_read_whatever_the_encoding(tmp_path, encoding):
    path = tmp_path / "é.gen"
    path.write_bytes("Pêche\nlocé\nPop\nRené , 0102\nZoë , 0101\n".encode(encoding))
    data = read_genepop(path)
    assert (data.title, data.loci, data.names) == ("Pêche", ["locé"], [["René", "Zoë"]])
    assert read_genepop(write_genepop(tmp_path / "again.gen", data)).names == data.names
