"""Provenance of results: which code produced them (models record the commit SHA)."""

import logging
import os
import re
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
# Set by a container build, where the image holds no git checkout.
COMMIT_ENV = "NEURALNE_GIT_COMMIT"
DIRTY_ENV = "NEURALNE_GIT_DIRTY"


def git_commit() -> dict[str, str | bool | None]:
    """Commit SHA of the code in use and whether the working tree has uncommitted changes.

    Outside a git checkout (a container image) the commit the image was built from is read from
    NEURALNE_GIT_COMMIT and NEURALNE_GIT_DIRTY ("true" or "false"), if the build set them.

    Returns:
        {"commit": SHA or None, "dirty": bool or None}; both None outside a git checkout (e.g. an
        installed wheel) or without git, unless the image recorded its commit.
    """
    try:
        # Fails unless git tracks this file: an installed copy may sit inside another repository.
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", "provenance.py"],
            cwd=PACKAGE_DIR,
            capture_output=True,
            check=True,
        )
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PACKAGE_DIR,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PACKAGE_DIR,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        sha = os.environ.get(COMMIT_ENV, "")
        if re.fullmatch(r"[0-9a-f]{40}", sha):
            logger.info("Commit %s for provenance from the image build (%s)", sha, COMMIT_ENV)
            # Unknown dirtiness stays unknown rather than reading as clean.
            dirty = {"true": True, "false": False}.get(os.environ.get(DIRTY_ENV, ""))
            return {"commit": sha, "dirty": dirty}
        logger.warning("No git commit available for provenance (not a git checkout?)")
        return {"commit": None, "dirty": None}
    return {"commit": sha, "dirty": bool(status.strip())}
