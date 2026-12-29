"""Checks of what a user gives, with errors in the user's terms.

Values may come from JSON, where a list of one can be a single value, a whole number can have a
decimal point, and infinity is a string.
"""

import math
import os
from collections.abc import Iterable
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

_WRITTEN = {"Inf": math.inf, "-Inf": -math.inf, "NaN": math.nan}


def number(name: str, value: Any) -> float:
    """A setting that is a number.

    Args:
        name: The setting.
        value: What was given.

    Returns:
        The number, which may be infinite or NaN: a check of its range refuses those.

    Raises:
        ValueError: If it is anything else.
    """
    if isinstance(value, str) and value in _WRITTEN:
        return _WRITTEN[value]
    if isinstance(value, bool | np.bool_) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def whole(name: str, value: Any, low: int, high: int | None = None) -> int:
    """A setting that is a whole number.

    Args:
        name: The setting.
        value: What was given.
        low: The smallest number allowed.
        high: The largest, or None.

    Returns:
        The number.

    Raises:
        ValueError: If it is anything else or out of range.
    """
    counts = isinstance(value, Integral) or (isinstance(value, Real) and value == value // 1)
    largest = math.inf if high is None else high
    if isinstance(value, bool | np.bool_) or not counts or not low <= value <= largest:
        limits = f"of at least {low}" if high is None else f"from {low} to {high}"
        raise ValueError(f"{name} must be a whole number {limits}, got {value!r}")
    return int(value)


def several(name: str, value: Any) -> list[Any]:
    """A setting that is one value or a sequence of them.

    Args:
        name: The setting.
        value: What was given.

    Returns:
        The values.

    Raises:
        ValueError: If it is missing, or a table of names and values.
    """
    if value is None or isinstance(value, dict):
        raise ValueError(f"{name} must be a value or several, got {value!r}")
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return list(value) if isinstance(value, Iterable) and not isinstance(value, str) else [value]


def pair(name: str, value: Any) -> tuple[float, float]:
    """A setting that is two numbers.

    Args:
        name: The setting.
        value: What was given.

    Returns:
        The numbers.

    Raises:
        ValueError: If it is anything else.
    """
    numbers = several(name, value)
    if len(numbers) != 2:
        raise ValueError(f"{name} must be two numbers, a lower and a higher one, got {value!r}")
    low, high = (number(name, each) for each in numbers)
    return low, high


def flag(name: str, value: Any) -> bool:
    """A setting that is on or off.

    Args:
        name: The setting.
        value: What was given.

    Returns:
        The value.

    Raises:
        ValueError: If it is anything but True or False.
    """
    if not isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return bool(value)


def choice(name: str, value: Any, words: Iterable[str]) -> str:
    """A setting that is one of a few words.

    Args:
        name: The setting.
        value: What was given.
        words: The words allowed.

    Returns:
        The word.

    Raises:
        ValueError: If it is anything else.
    """
    words = tuple(words)
    if not isinstance(value, str) or value not in words:
        *first, last = map(repr, words)
        raise ValueError(f"{name} must be {', '.join(first)} or {last}, got {value!r}")
    return value


def as_path(name: str, value: Any) -> Path:
    """A setting that is the path of a file or folder.

    Args:
        name: The setting.
        value: What was given. "~" is the home folder.

    Returns:
        The path, with "~" filled in.

    Raises:
        ValueError: If it is anything else, or starts with "~" and a user that doesn't exist.
    """
    if not isinstance(value, str | os.PathLike) or not str(value).strip():
        raise ValueError(f"{name} must be a path, got {value!r}")
    try:
        return Path(value).expanduser()
    except RuntimeError as error:
        raise ValueError(f"{name}: there is no home folder for {str(value)!r}") from error
