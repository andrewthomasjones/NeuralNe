import re
from pathlib import Path

import neuralne

# The R package's, so this file is left out of the Python package's source archive.
DESCRIPTION = Path(__file__).parents[2] / "DESCRIPTION"


def numbers(version):
    return tuple(int(number) for number in version.split("."))


def test_the_r_package_has_the_same_version():
    """Releases go out together; in between, R ends in .9000 and Python in .dev0.

    An early release of Python alone, such as 0.1.0a1, comes before the release that R is heading
    for, so its numbers are never behind R's.
    """
    (r_version,) = re.findall(r"^Version: (.+)$", DESCRIPTION.read_text("utf-8"), re.MULTILINE)
    early = re.fullmatch(r"([\d.]+)(?:a|b|rc)\d+", neuralne.__version__)
    if early:
        assert r_version.endswith(".9000")
        assert numbers(early[1]) >= numbers(r_version.removesuffix(".9000"))
    else:
        assert re.sub(r"\.9000$", ".dev0", r_version) == neuralne.__version__
