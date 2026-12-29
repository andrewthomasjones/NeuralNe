"""Tests for neuralne.timing (timed blocks and environment capture)."""

import logging
import sys
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from neuralne import timing
from neuralne.timing import (
    THREAD_ENV_VARS,
    TimingRecord,
    environment_info,
    records_to_frame,
    thread_settings,
    timed,
)


def test_timed_measures_wall_time_and_logs(caplog):
    """A sleeping block takes at least its sleep in wall time, and CPU time is recorded."""
    with caplog.at_level(logging.INFO, logger="neuralne.timing"), timed("nap", n=3) as t:
        time.sleep(0.05)
    assert t.wall_s >= 0.045
    # Process CPU time counts every thread, so threads left running by earlier tests (e.g.
    # torch's) can use CPU during the sleep; CI once saw cpu_s slightly above wall_s here.
    assert t.cpu_s >= 0
    assert t.meta == {"n": 3}
    assert "nap took" in caplog.text


def test_timed_measures_cpu_time():
    """Busy work registers CPU time."""
    with timed("busy") as t:
        sum(i * i for i in range(300_000))
    assert t.cpu_s > 0


def test_timed_records_even_when_block_raises():
    """Failed runs are timed too."""
    with pytest.raises(RuntimeError), timed("fails") as t:
        raise RuntimeError("boom")
    assert t.wall_s >= 0


def test_records_to_frame_flattens_meta():
    """Meta keys become columns; missing keys become NaN."""
    recs = [
        TimingRecord("a", 1.0, 0.5, {"design": "S50", "worker": 1}),
        TimingRecord("b", 2.0, 1.5, {"design": "S100"}),
    ]
    df = records_to_frame(recs)
    assert list(df["label"]) == ["a", "b"]
    assert list(df["design"]) == ["S50", "S100"]
    assert pd.isna(df.loc[1, "worker"])


def test_records_to_frame_empty_has_core_columns():
    """An empty list still gives the core columns."""
    assert list(records_to_frame([]).columns) == ["label", "wall_s", "cpu_s"]


def test_thread_settings_reads_env(monkeypatch):
    """Set variables are reported, unset ones are None."""
    for name in THREAD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    settings = thread_settings()
    assert settings["OMP_NUM_THREADS"] == "2"
    assert settings["MKL_NUM_THREADS"] is None


def test_environment_info_has_expected_fields():
    """The snapshot carries every setting that affects run times."""
    info = environment_info()
    for key in (
        "platform",
        "python",
        "cpu_model",
        "cpu_count",
        "ram_gb",
        "container",
        "accelerators",
        "threads",
        "packages",
    ):
        assert key in info
    assert info["cpu_count"] >= 1
    assert info["ram_gb"] is None or info["ram_gb"] > 0
    assert info["packages"]["numpy"] is not None
    assert info["packages"]["neuralne"] is not None
    assert set(info["accelerators"]) == {"cuda", "mps"}
    assert isinstance(info["cpu_model"], str)
    assert info["cpu_model"]


def test_container_flag_from_env(monkeypatch):
    """The image sets NEURALNE_CONTAINER=1."""
    monkeypatch.setenv("NEURALNE_CONTAINER", "1")
    assert timing._in_container() is True


def test_cpu_model_falls_back_when_unreadable(monkeypatch, caplog):
    """If the OS query fails, a fallback string is returned with a warning."""

    def broken(*args, **kwargs):
        raise OSError("no sysctl")

    monkeypatch.setattr(timing.subprocess, "run", broken)
    monkeypatch.setattr(timing.Path, "read_text", broken)
    with caplog.at_level(logging.WARNING, logger="neuralne.timing"):
        model = timing._cpu_model()
    assert isinstance(model, str)
    assert model
    assert "Could not read CPU model" in caplog.text


def test_missing_package_version_is_none(monkeypatch):
    """Packages that are not installed are reported as None."""
    monkeypatch.setattr(timing, "_VERSIONED_PACKAGES", ("numpy", "surely_not_a_package_xyz"))
    versions = timing._package_versions()
    assert versions["numpy"] is not None
    assert versions["surely_not_a_package_xyz"] is None


def test_ram_none_when_sysconf_unavailable(monkeypatch):
    """Platforms without sysconf report None rather than crashing."""

    def broken(name):
        raise ValueError(name)

    monkeypatch.setattr(timing.os, "sysconf", broken, raising=False)  # Windows has no sysconf
    assert timing._total_ram_gb() is None
    monkeypatch.delattr(timing.os, "sysconf")  # as on Windows
    assert timing._total_ram_gb() is None


def test_cpu_model_on_linux_reads_proc_cpuinfo(monkeypatch, tmp_path):
    """On Linux the model name comes from /proc/cpuinfo."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: Test CPU 9000\nflags\t: fpu\n")
    monkeypatch.setattr(timing.sys, "platform", "linux")
    monkeypatch.setattr(timing, "PROC_CPUINFO", cpuinfo)
    assert timing._cpu_model() == "Test CPU 9000"


def test_cpu_model_on_linux_without_model_line(monkeypatch, tmp_path, caplog):
    """A cpuinfo without any model line falls back to "unknown", with a warning."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\n")
    monkeypatch.setattr(timing.sys, "platform", "linux")
    monkeypatch.setattr(timing, "PROC_CPUINFO", cpuinfo)
    monkeypatch.setattr(timing.platform, "processor", lambda: "")
    with caplog.at_level(logging.WARNING, logger="neuralne.timing"):
        assert timing._cpu_model() == "unknown"
    assert "Could not read CPU model" in caplog.text


def test_accelerators_reported_when_torch_present(monkeypatch):
    """With torch importable, CUDA/MPS availability comes from torch.

    torch is not a dependency until the NPE features land, so a minimal stand-in module is
    used; once torch is installed this path is exercised for real by environment_info().
    """
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert timing._accelerators() == {"cuda": False, "mps": True}


def test_records_to_frame_rejects_meta_clashing_with_core_columns():
    """Regression: a meta key named like a core column used to overwrite it silently."""
    with pytest.raises(ValueError, match="clash"):
        records_to_frame([TimingRecord("a", 1.0, 0.5, {"wall_s": 9})])


def test_cpu_model_on_linux_arm_uses_hardware_line(monkeypatch, tmp_path):
    """Regression: ARM cpuinfo without "model name" fell through to "unknown" silently."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nCPU part\t: 0xd0c\nHardware\t: Neoverse-N1 board\n")
    monkeypatch.setattr(timing.sys, "platform", "linux")
    monkeypatch.setattr(timing, "PROC_CPUINFO", cpuinfo)
    assert timing._cpu_model() == "Neoverse-N1 board"


def test_usable_cpus_positive():
    """Usable CPUs is reported and within the machine total."""
    usable = environment_info()["usable_cpus"]
    assert usable is not None
    assert 1 <= usable <= environment_info()["cpu_count"]
