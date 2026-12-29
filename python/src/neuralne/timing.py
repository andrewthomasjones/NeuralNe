"""Timing and environment capture.

Runtime is a first-class result: every simulation batch, training run and
estimation call is wrapped in `timed`, and results carry an `environment_info` snapshot so that
timings from different machines can be compared.
"""

import logging
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Environment variables that cap the threads used by numerical libraries. Timings are only
# comparable if these are set explicitly, so they are recorded with every timing.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# Where Linux reports the CPU model; a module constant so tests can point it elsewhere.
PROC_CPUINFO = Path("/proc/cpuinfo")
_CPUINFO_MODEL_KEYS = ("model name", "hardware", "cpu model")

_VERSIONED_PACKAGES = ("neuralne", "numpy", "scipy", "pandas", "torch", "moments", "msprime")


@dataclass
class TimingRecord:
    """One timed block.

    Attributes:
        label: What was timed, e.g. "simulate" or "estimate/neestimator".
        wall_s: Wall-clock seconds.
        cpu_s: CPU seconds of this process (user + system). Work done in child processes, such
            as simulator workers or external binaries, is not included; time those separately.
        meta: Free-form context (design, dataset id, worker count...), stored alongside.
    """

    label: str
    wall_s: float = float("nan")
    cpu_s: float = float("nan")
    meta: dict[str, Any] = field(default_factory=dict)


@contextmanager
def timed(label: str, **meta: Any) -> Iterator[TimingRecord]:
    """Time a block of code and log the result at INFO.

    The record is filled in when the block exits, including when it raises, so failed runs
    are timed too.

    Args:
        label: What is being timed.
        **meta: Extra context stored in the record's `meta`.

    Yields:
        The `TimingRecord`, whose `wall_s` and `cpu_s` are set on exit.

    Example:
        >>> with timed("simulate", n=100) as t:
        ...     pass
        >>> t.wall_s >= 0
        True
    """
    record = TimingRecord(label=label, meta=dict(meta))
    wall0, cpu0 = time.perf_counter(), time.process_time()
    try:
        yield record
    finally:
        record.wall_s = time.perf_counter() - wall0
        record.cpu_s = time.process_time() - cpu0
        logger.info("%s took %.3f s wall, %.3f s CPU", label, record.wall_s, record.cpu_s)


def records_to_frame(records: Iterable[TimingRecord]) -> pd.DataFrame:
    """Flatten timing records into a DataFrame, one row per record, `meta` keys as columns.

    Args:
        records: Timing records.

    Returns:
        DataFrame with columns label, wall_s, cpu_s and one column per meta key.

    Raises:
        ValueError: If a meta key would overwrite one of the core columns.
    """
    rows = []
    for r in records:
        row = asdict(r)
        meta = row.pop("meta")
        clash = set(meta) & set(row)
        if clash:
            raise ValueError(f"meta keys {sorted(clash)} clash with core timing columns")
        row.update(meta)
        rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else ["label", "wall_s", "cpu_s"])


def thread_settings() -> dict[str, str | None]:
    """Report the thread-count environment variables, None where unset.

    Returns:
        Mapping from variable name to its value.
    """
    return {name: os.environ.get(name) for name in THREAD_ENV_VARS}


def _cpu_model() -> str:
    """Best-effort CPU model name.

    Returns:
        The model string, or platform.processor() (or "unknown") if it cannot be read.
    """
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return out.stdout.strip()
        if PROC_CPUINFO.exists():
            for line in PROC_CPUINFO.read_text().splitlines():
                # x86 uses "model name"; many ARM kernels only report "Hardware" or "cpu model".
                if line.lower().startswith(_CPUINFO_MODEL_KEYS):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    logger.warning("Could not read CPU model; falling back to platform.processor()")
    return platform.processor() or "unknown"


def _usable_cpus() -> int | None:
    """CPUs this process may run on (respects CPU affinity, e.g. `docker run --cpuset-cpus`).

    cgroup CPU quotas (`docker run --cpus`) are not reflected; record those separately if used.

    Returns:
        Usable CPU count, or None if unknown.
    """
    # os.process_cpu_count exists from Python 3.13; earlier versions fall back to cpu_count.
    return getattr(os, "process_cpu_count", os.cpu_count)()


def _total_ram_gb() -> float | None:
    """Physical memory in GB, or None where the platform does not report it.

    Returns:
        Total RAM in gigabytes, or None.
    """
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return None


def _in_container() -> bool:
    """Whether we appear to be running inside a container.

    Returns:
        True if there is a Docker marker file or the NEURALNE_CONTAINER variable is 1.
    """
    return Path("/.dockerenv").exists() or os.environ.get("NEURALNE_CONTAINER") == "1"


def _package_versions() -> dict[str, str | None]:
    """Versions of the packages that affect results or speed, None if not installed.

    Returns:
        Mapping from package name to version string.
    """
    versions: dict[str, str | None] = {}
    for name in _VERSIONED_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _accelerators() -> dict[str, bool]:
    """Which torch accelerators are available; all False if torch is not installed.

    Returns:
        Mapping with keys "cuda" and "mps".
    """
    try:
        import torch  # optional dependency, so imported here rather than at module level
    except ImportError:
        return {"cuda": False, "mps": False}
    return {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}


def environment_info() -> dict[str, Any]:
    """Snapshot of the hardware and software environment, stored with every set of timings.

    Returns:
        Dict with platform, python, cpu_model, cpu_count (machine), usable_cpus, ram_gb,
        container, accelerators, thread settings and package versions.
    """
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "usable_cpus": _usable_cpus(),
        "ram_gb": _total_ram_gb(),
        "container": _in_container(),
        "accelerators": _accelerators(),
        "threads": thread_settings(),
        "packages": _package_versions(),
    }
