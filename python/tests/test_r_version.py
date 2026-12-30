import re
from pathlib import Path

import neuralne

# The R package's, so this file is left out of the Python package's source archive.
DESCRIPTION = Path(__file__).parents[2] / "DESCRIPTION"


def test_the_r_package_has_the_same_version():
    """Releases go out together. In between, R ends in .9000 and Python is a pre-release."""
    (r_version,) = re.findall(r"^Version: (.+)$", DESCRIPTION.read_text("utf-8"), re.MULTILINE)
    if re.search(r"[a-z]", neuralne.__version__):  # such as 0.1.0a1 or 0.1.0.dev0
        assert r_version.endswith(".9000")
    else:
        assert r_version == neuralne.__version__
