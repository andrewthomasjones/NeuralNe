"""The small model that the R package ships still works, which R's own tests in CI can't show."""

from pathlib import Path

import pytest

import neuralne

EXAMPLE = Path(__file__).resolve().parents[2] / "inst" / "extdata"


@pytest.mark.skipif(not EXAMPLE.is_dir(), reason="the R package is not here")
def test_the_model_in_the_r_package_estimates(tmp_path: Path) -> None:
    """If this fails after `COMPATIBILITY` was raised, make it again, as the R package's example.R does.

    Args:
        tmp_path: Folder for the cache.
    """
    (result,) = neuralne.estimate_ne(
        EXAMPLE / "lake.gen", model=EXAMPLE / "model", cache_dir=tmp_path
    )
    assert result.estimate == pytest.approx(103, rel=0.02)
