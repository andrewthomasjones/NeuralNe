import ast
import logging
import logging.handlers
import pickle
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import neuralne
from neuralne import events
from neuralne.datasets import load_datasets
from neuralne.io import from_alleles, from_counts, read_genepop, write_genepop
from neuralne.io.describe import count_chromosomes, read_map
from neuralne.settings import ModelSettings, plan_model

SOURCE = Path(neuralne.__file__).parent


def written(path, *args, **options):
    """Simulate samples, write them to a genepop file, and return them with its path."""
    simulated = neuralne.simulate_pop(*args, **options)
    return replace(simulated, path=simulated.write_genepop(path))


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


def test_every_warning_code_is_published():
    direct = {
        ast.literal_eval(node.args[0])
        for path in SOURCE.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "warn"
        and isinstance(node.args[0], ast.Constant)
    }  # fmt: skip
    assert direct | {code for code, _ in events.WARNINGS.values()} == set(neuralne.WARNING_CODES)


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
                      progress=seen.append, cores=1)  # fmt: skip
    by_code = {w.code: w for w in found}
    assert len(by_code) == len(found)  # each said once
    assert {"individuals_dropped", "loci_dropped", "training_cut_short"} <= set(by_code)
    assert str(by_code["individuals_dropped"]) == (
        "a.gen: left out 1 individual, missing over 50% of their loci: s1_4"
    )
    assert by_code["individuals_dropped"].population == 1
    assert by_code["loci_dropped"].label == "a.gen"
    assert by_code["loci_dropped"].message.startswith("left out 1 locus with no variation")
    assert "max_steps" in by_code["training_cut_short"].message
    training = [p for p in seen if p.stage != "simulating"]
    assert [(p.stage, p.done) for p in training] == [
        ("training", 0), ("training", 2), ("training", 4), ("trained", 4)]  # fmt: skip
    assert training[1].elapsed > 0
    assert np.isfinite(training[1].loss)
    assert training[-1].elapsed >= training[1].elapsed
    assert np.isfinite(training[-1].loss)
    assert {p.label for p in seen} == {"a.gen"}


def test_progress_says_why_no_trained_model_fits(tmp_path, quick):
    path = written(tmp_path / "a.gen", 80, 8, 20).path
    calls = []
    for prior in ((10, 1000), (10, 900)):
        seen = []
        neuralne.train_ne_model(path, prior=prior, training=quick, cache_dir=tmp_path, cores=1,
                                progress=seen.append)  # fmt: skip
        calls.append([p for p in seen if p.available is False])
    # The first had no model at all to compare with; the second names the closest, which differs.
    (empty,) = calls[0]
    assert (empty.stage, empty.done, empty.label, empty.differs) == ("simulating", 0, "a.gen", None)
    (told,) = calls[1]
    assert (told.stage, told.done, told.label, told.differs) == ("simulating", 0, "a.gen", "prior")


def test_individuals_are_placed_in_their_population_or_sample(tmp_path):
    counts = np.random.default_rng(1).integers(0, 3, (2, 10, 30)).astype(np.int8)
    counts[1, 3, :20] = -1
    path = write_genepop(tmp_path / "a.gen", from_counts(list(counts)))
    for generations, expected in [
        (None, "a.gen, population 2: left out 1 individual, missing over 50% of their loci: s2_4"),
        ([0, 1], "a.gen: left out 1 individual of sample 2, missing over 50% of their loci: s2_4"),
    ]:
        _, found = caught(load_datasets, path, generations)
        assert [str(w) for w in found] == [expected]


def test_a_reused_model_that_was_cut_short_warns_again(tmp_path, quick):
    path = written(tmp_path / "a.gen", 80, 8, 20).path
    for reused in (False, True):
        (model,), found = caught(
            neuralne.train_ne_model, path, training=quick, cache_dir=tmp_path, cores=1
        )
        assert model.reused is reused
        assert "training_cut_short" in [w.code for w in found]
    _, found = caught(neuralne.estimate_ne, path, model=model, cores=1)
    assert [w.code for w in found].count("training_cut_short") == 1
    result = {**model.meta["result"], "stop_reason": "max_seconds"}
    out_of_time = replace(model, meta={**model.meta, "result": result})
    _, found = caught(neuralne.estimate_ne, path, model=out_of_time, cores=1)
    (warning,) = [w for w in found if w.code == "training_cut_short"]
    assert "reached max_time before its loss levelled off" in warning.message


def test_the_slow_simulation_warning_uses_fitting_words(tmp_path, quick, monkeypatch):
    monkeypatch.setattr("neuralne.train.fit.SINGLE_CORE_BOUND", -1.0)
    path = written(tmp_path / "a.gen", 80, 8, 20).path
    _, found = caught(neuralne.train_ne_model, path, training=quick, cache_dir=tmp_path, cores=1)
    (warning,) = [w for w in found if w.code == "slow_simulation"]
    assert "fitting an NPE model waited for simulations" in warning.message
    assert "more cores" in warning.message


def test_warnings_as_errors_do_not_lose_the_model(tmp_path, quick, monkeypatch):
    monkeypatch.setattr("neuralne.train.fit.SINGLE_CORE_BOUND", -1.0)  # always "slow"
    path = written(tmp_path / "a.gen", 80, 8, 20).path
    with warnings.catch_warnings(), pytest.raises(neuralne.NeWarning):
        warnings.simplefilter("error", neuralne.NeWarning)
        neuralne.train_ne_model(path, training=quick, cache_dir=tmp_path, cores=1)
    assert len(neuralne.cached_models(tmp_path)) == 1


def test_few_missing_genotypes_warn_once_and_many_warn_of_the_model(tmp_path, quick):
    counts = np.random.default_rng(1).integers(0, 3, (20, 150)).astype(np.int8)
    settings = {"maf": 0.0, "cache_dir": tmp_path}
    counts[0, 0] = -1  # 1 of 3,000 genotypes: rounds to a rate of 0
    few = write_genepop(tmp_path / "few.gen", from_counts([counts]))
    (estimate,), found = caught(neuralne.estimate_ne, few, training=quick, **settings, cores=1)
    assert [w.code for w in found if "missing" in w.code] == ["missing_rate_rounded"]
    _, found = caught(plan_model, load_datasets(few)[0], ModelSettings(missing_range=(0, 0.1)))
    assert found == []
    counts[1, :60] = -1
    many = write_genepop(tmp_path / "many.gen", from_counts([counts]))
    _, found = caught(neuralne.estimate_ne, many, model=estimate.model, cores=1)
    assert [w.code for w in found if "missing" in w.code] == ["missing_rate_outside_model"]


def test_genotypes_missing_only_at_unused_loci_are_not_mentioned(tmp_path):
    counts = np.random.default_rng(1).integers(0, 3, (20, 150)).astype(np.int8)
    counts[:, 0] = -1  # no calls at all
    counts[:, 1:30] = 0  # no variation, and half the individuals missing
    counts[:10, 1:30] = -1
    path = write_genepop(tmp_path / "a.gen", from_counts([counts]))
    _, found = caught(plan_model, load_datasets(path, maf=0.0)[0], ModelSettings())
    assert "missing_rate_rounded" not in [w.code for w in found]


def test_a_missing_genotype_at_an_unused_locus_with_a_repeated_name_is_not_mentioned(tmp_path):
    counts = np.random.default_rng(1).integers(0, 3, (20, 150)).astype(np.int8)
    counts[:, 0] = 0  # no variation, so unused, and the only missing genotype
    counts[3, 0] = -1
    names = ["loc2", *(f"loc{i}" for i in range(2, 151))]  # the first two share a name
    path = write_genepop(tmp_path / "a.gen", from_counts([counts], names))
    _, found = caught(plan_model, load_datasets(path, maf=0.0)[0], ModelSettings())
    assert "missing_rate_rounded" not in [w.code for w in found]


def test_a_warning_survives_pickling():
    warning = pickle.loads(pickle.dumps(neuralne.NeWarning("a_code", "text", "a.gen", 2)))
    assert (warning.code, warning.label, warning.population) == ("a_code", "a.gen", 2)
    assert str(warning) == "a.gen: text"


def test_progress_of_simulating_first(tmp_path, quick, monkeypatch):
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)
    codes = np.random.default_rng(3).integers(100, 104, (6, 4, 2))
    path = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    seen = []
    caught(neuralne.train_ne_model, path, training=quick, cache_dir=tmp_path,
           progress=seen.append)  # fmt: skip
    # On the default cores, as the one test of the whole of training with worker processes.
    simulating = [p for p in seen if p.stage == "simulating" and p.total]
    # 8 datasets to a batch: two sets of 8 that test the model, then 16 that it learns from.
    assert [(p.done, p.total, p.data) for p in simulating] == [
        (1, 1, "validation"),
        (1, 1, "calibration"),
        (1, 2, "training"),
        (2, 2, "training"),
    ]
    assert (seen[0].stage, seen[0].done, seen[0].total) == ("simulating", 0, None)


def test_progress_every_few_steps_but_loss_only_at_checks(tmp_path):
    """The bar's step number moves before the first check, which is where the loss is made."""
    counts = np.random.default_rng(1).integers(0, 3, (10, 20)).astype(np.int8)
    path = write_genepop(tmp_path / "a.gen", from_counts([counts]))
    options = neuralne.TrainingOptions(
        network="small", max_steps=32, eval_every=30, batch_size=8, n_validation=8,
        n_calibration=8,
    )  # fmt: skip
    seen = []
    neuralne.train_ne_model(path, training=options, cache_dir=tmp_path, cores=1,
                            progress=seen.append)  # fmt: skip
    training = [p for p in seen if p.stage == "training" and p.done]
    assert [(p.done, p.loss is None) for p in training] == [(10, True), (20, True), (30, False)]
    assert all(p.elapsed > 0 for p in training)
    (trained,) = [p for p in seen if p.stage == "trained"]
    assert (trained.done, trained.loss is None) == (32, False)


def test_progress_of_simulating_a_population(tmp_path):
    seen = []
    simulated = neuralne.simulate_pop(50, 5, 10, progress=seen.append)
    assert [(p.label, p.stage, p.done, p.available) for p in seen] == [
        ("simulated population", "simulating", 0, None)
    ]
    assert simulated.path is None


def test_the_users_own_log_is_left_as_it_was(tmp_path, quick):
    path = written(tmp_path / "a.gen", 80, 8, 20).path
    logger = logging.getLogger("neuralne.train.loop")
    before = (logger.level, list(logger.filters), logger.disabled)
    root, logged = logging.getLogger(), logging.handlers.BufferingHandler(10**6)
    level = root.level
    root.addHandler(logged)  # takes every message that is let through
    root.setLevel(logging.WARNING)
    try:
        caught(neuralne.train_ne_model, path, training=quick, cache_dir=tmp_path,
               progress=lambda _: None, cores=1)  # fmt: skip
        logger.warning("heard")
    finally:
        root.setLevel(level)
        root.removeHandler(logged)
    assert "heard" in [r.msg for r in logged.buffer]
    assert not [r.msg for r in logged.buffer if r.levelno < logging.WARNING]
    assert (logger.level, logger.filters, logger.disabled) == before


def test_loggers_disabled_by_the_users_logging_setup_are_heard(tmp_path, quick):
    """Regression: dictConfig() disables loggers that exist, and with them went every warning."""
    counts = np.random.default_rng(1).integers(0, 3, (10, 30)).astype(np.int8)
    counts[:, 0] = 0
    path = write_genepop(tmp_path / "a.gen", from_counts([counts]))
    loggers = [logging.getLogger(name) for name in events._LOGGERS]
    logged, seen = logging.handlers.BufferingHandler(10**6), []
    logging.getLogger().addHandler(logged)
    try:
        for logger in loggers:
            logger.disabled = True
        _, found = caught(neuralne.estimate_ne, path, training=quick, cache_dir=tmp_path,
                          progress=seen.append, cores=1)  # fmt: skip
        assert all(logger.disabled for logger in loggers)
    finally:
        for logger in loggers:
            logger.disabled = False
        logging.getLogger().removeHandler(logged)
    assert "loci_dropped" in [w.code for w in found]
    assert "trained" in [p.stage for p in seen]
    assert not [r for r in logged.buffer if r.name in events._LOGGERS]


def test_every_call_warns_again_and_names_the_callers_line(tmp_path):
    """Regression: by default Python shows a warning from one line only once in a session."""
    codes = np.random.default_rng(3).integers(100, 102, (8, 6, 2))
    path = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    with warnings.catch_warnings(record=True) as seen:
        warnings.resetwarnings()
        warnings.simplefilter("default")
        for _ in range(2):
            neuralne.check_data(path, markers="microsatellites", n=10)
    found = [w for w in seen if isinstance(w.message, neuralne.NeWarning)]
    assert [w.message.code for w in found].count("all_biallelic") == 2
    assert {w.filename for w in found} == {__file__}


def test_a_detailed_log_stays_detailed(tmp_path, quick, caplog):
    """Regression: without progress, the user's own INFO messages were lost."""
    path = written(tmp_path / "a.gen", 80, 8, 20).path
    with caplog.at_level(logging.DEBUG, logger="neuralne"):
        caught(neuralne.train_ne_model, path, training=quick, cache_dir=tmp_path, cores=1)
    assert any(r.name == "neuralne.train.loop" and "Step 2" in r.message for r in caplog.records)


def test_low_diversity_microsatellites_must_be_named(tmp_path):
    codes = np.random.default_rng(3).integers(100, 102, (8, 6, 2))
    path = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    with pytest.raises(ValueError, match=r"m\.gen: can't tell .* up to 101 .* Set markers"):
        neuralne.check_data(path, n=10)
    two = write_genepop(tmp_path / "two.gen", from_alleles([codes, codes]))
    with pytest.raises(ValueError, match=r"two\.gen: can't tell"):
        neuralne.check_data(two, generations=[0, 1], n=10)
    for markers in ("snps", "microsatellites"):
        table, _ = caught(neuralne.check_data, path, markers=markers, n=10)
        assert len(table)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_accented_names_are_read_whatever_the_encoding(tmp_path, encoding):
    path = tmp_path / "é.gen"
    path.write_bytes("Titre accentué\nlocé\nPop\né1 , 0102\në2 , 0101\n".encode(encoding))
    data = read_genepop(path)
    assert (data.title, data.loci, data.names) == ("Titre accentué", ["locé"], [["é1", "ë2"]])
    assert read_genepop(write_genepop(tmp_path / "again.gen", data)).names == data.names
    table = tmp_path / "map.csv"
    table.write_bytes("locus,chromosome,position\nlocé,1,2.5\n".encode(encoding))
    assert count_chromosomes(table, ["locé"]) == 1
    assert read_map(table, ["locé"])[1].tolist() == [2.5]


def test_bytes_of_no_known_encoding_are_replaced(tmp_path):
    path = tmp_path / "odd.gen"
    path.write_bytes(b"\xe9 \x81\nL1\nPop\na , 0102\n")  # 0x81 is nothing in cp1252
    assert read_genepop(path).title == "é \ufffd"
