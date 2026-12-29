import math
from pathlib import Path, PurePath

import numpy as np
import pytest

from neuralne.checks import as_path, choice, flag, number, pair, several, whole


@pytest.mark.parametrize(
    ("given", "plain"), [(3, 3), (3.0, 3), (np.int64(3), 3), (np.float32(3), 3)]
)
def test_whole_numbers(given, plain):
    assert whole("n", given, 1, 9) == plain
    assert type(whole("n", given, 1, 9)) is int


@pytest.mark.parametrize("bad", [0, 10, 2.5, True, "3", None, [3], math.inf, math.nan])
def test_what_is_not_a_whole_number(bad):
    with pytest.raises(ValueError, match=r"^n must be a whole number from 1 to 9, got "):
        whole("n", bad, 1, 9)


def test_a_whole_number_without_a_largest():
    assert whole("n", 10**9, 1) == 10**9
    with pytest.raises(ValueError, match="of at least 1, got 0"):
        whole("n", 0, 1)
    with pytest.raises(ValueError, match="from -5 to 0, got 1"):
        whole("n", 1, -5, 0)


def test_numbers():
    assert number("x", np.float32(0.5)) == 0.5
    assert number("x", 2) == 2
    # As JSON between R and Python has them.
    assert (number("x", "Inf"), number("x", "-Inf")) == (math.inf, -math.inf)
    assert math.isnan(number("x", "NaN"))
    for bad in ("2", True, None, [1], np.array([1.0])):
        with pytest.raises(ValueError, match=r"^x must be a number, got"):
            number("x", bad)


def test_one_value_or_several():
    assert several("x", 5) == [5]
    assert several("x", "ab") == ["ab"]
    assert several("x", (1, 2)) == several("x", np.array([1, 2])) == [1, 2]
    assert several("x", np.array(5)) == [5]
    for bad in (None, {"a": 1}):
        with pytest.raises(ValueError, match=r"^x must be a value or several"):
            several("x", bad)


def test_pairs_flags_and_choices():
    assert pair("x", [1, 2.5]) == (1.0, 2.5)
    for bad in (5, (1, 2, 3), "ab"):
        with pytest.raises(ValueError, match=r"^x must be two numbers"):
            pair("x", bad)
    with pytest.raises(ValueError, match=r"^x must be a number, got 'b'"):
        pair("x", (1, "b"))
    assert flag("x", np.True_) is True
    with pytest.raises(ValueError, match=r"^x must be True or False, got 1"):
        flag("x", 1)
    assert choice("x", "b", ("a", "b", "c")) == "b"
    for bad in ("d", 1, ["a"]):
        with pytest.raises(ValueError, match=r"^x must be 'a', 'b' or 'c', got"):
            choice("x", bad, ("a", "b", "c"))


def test_paths():
    assert as_path("x", "~/a.gen") == Path.home() / "a.gen"
    assert as_path("x", PurePath("a.gen")) == Path("a.gen")  # any object with a path
    for bad in (5, None, "", " ", ["a"]):
        with pytest.raises(ValueError, match=r"^x must be a path, got"):
            as_path("x", bad)


def test_the_home_folder_of_nobody(monkeypatch):
    def unknown(self):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr("pathlib.Path.expanduser", unknown)
    with pytest.raises(ValueError, match=r"^x: there is no home folder for '~nobody/a'"):
        as_path("x", "~nobody/a")
