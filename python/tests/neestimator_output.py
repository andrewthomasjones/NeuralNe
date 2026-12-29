"""Read the linkage-disequilibrium results in a NeEstimator v2.1 output file (test data only)."""

import math
import re

_NUMBER = r"(Infinite|[-\d.]+)"


def _values(text: str) -> list[float]:
    """The numbers in a piece of a line ("Infinite" is +inf)."""
    return [math.inf if t == "Infinite" else float(t) for t in re.findall(_NUMBER, text)]


def _row(block: str, label: str, lines: int = 1) -> list:
    """The numbers after `label` on its line, or on that line and the next as two lists."""
    match = re.search(re.escape(label) + r"(.*)" + r"\n(.*)" * (lines - 1), block)
    rows = [_values(group) for group in match.groups()]
    return rows if lines > 1 else rows[0]


def _parse_block(block: str) -> dict[str, list[float]]:
    """One population's results, from the text after its "Population N" line."""
    header = block.split("Lowest Allele Frequency Used", 1)[1].splitlines()[0]
    parametric = _row(block, "* Parametric", lines=2)
    jackknife = _row(block, "* JackKnife on Samples", lines=2)
    return {
        # "0+" heads the column in which no allele is excluded.
        "critical": [0.0 if t == "0+" else float(t) for t in re.findall(r"[\d.]+\+?", header)],
        "estimate": _row(block, "Estimated Ne^ ="),
        "parametric_lower": parametric[0],
        "parametric_upper": parametric[1],
        "jackknife_lower": jackknife[0],
        "jackknife_upper": jackknife[1],
        "sample_size": _row(block, "Harmonic Mean Sample Size ="),
        "comparisons": _row(block, "Independent Comparisons ="),
        "r2": _row(block, "OverAll r^2 ="),
    }


def parse_ld_output(text: str) -> list[dict[str, list[float]]]:
    """Read every population's LD results.

    Args:
        text: The output file.

    Returns:
        One dict per population, each value a list with one number per critical value.
    """
    return [_parse_block(block) for block in re.split(r"\nPopulation\s+\d+", text)[1:]]
