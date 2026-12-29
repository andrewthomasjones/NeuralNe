"""Tests for the provenance helper."""

import subprocess

from neuralne import provenance


def test_git_commit_in_checkout():
    """Inside this repo the commit is a 40-character SHA and dirtiness is a bool."""
    info = provenance.git_commit()
    assert isinstance(info["commit"], str) and len(info["commit"]) == 40
    assert isinstance(info["dirty"], bool)


def test_git_commit_outside_checkout(monkeypatch, tmp_path, caplog):
    """Outside a git checkout (e.g. an installed wheel) both fields are None, with a warning."""
    monkeypatch.setattr(provenance, "PACKAGE_DIR", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert provenance.git_commit() == {"commit": None, "dirty": None}
    assert "No git commit" in caplog.text


def test_git_commit_without_git(monkeypatch):
    """A missing git executable is handled the same way."""

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert provenance.git_commit() == {"commit": None, "dirty": None}


def test_git_commit_from_image_build(monkeypatch):
    """Regression: models trained in a container image (no git) recorded no commit."""

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    monkeypatch.setenv(provenance.COMMIT_ENV, "a" * 40)
    monkeypatch.setenv(provenance.DIRTY_ENV, "false")
    assert provenance.git_commit() == {"commit": "a" * 40, "dirty": False}
    monkeypatch.setenv(provenance.DIRTY_ENV, "true")
    assert provenance.git_commit()["dirty"] is True
    monkeypatch.delenv(provenance.DIRTY_ENV)
    assert provenance.git_commit() == {"commit": "a" * 40, "dirty": None}


def test_git_commit_ignores_malformed_image_commit(monkeypatch):
    """An empty or malformed build value (e.g. a local build without the argument) is not used."""

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    for value in ("", "abc", "g" * 40):
        monkeypatch.setenv(provenance.COMMIT_ENV, value)
        assert provenance.git_commit() == {"commit": None, "dirty": None}
