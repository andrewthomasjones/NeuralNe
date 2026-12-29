import re
from pathlib import Path

import neuralne

# The R package's, so this file is left out of the Python package's source archive.
DESCRIPTION = Path(__file__).parents[2] / "DESCRIPTION"


def test_the_r_package_has_the_same_version():
    """Both are released together; in between, R ends a version in .9000 and Python in .dev0."""
    (r_version,) = re.findall(r"^Version: (.+)$", DESCRIPTION.read_text("utf-8"), re.MULTILINE)
    assert re.sub(r"\.9000$", ".dev0", r_version) == neuralne.__version__
