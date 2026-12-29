from importlib.metadata import version

import neuralne


def test_version_matches_the_installed_distribution():
    assert neuralne.__version__ == version("neuralne")
