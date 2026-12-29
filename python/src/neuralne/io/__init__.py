"""Reading and writing genotype files. All input is GENEPOP."""

from neuralne.io.genepop import (
    GenepopData,
    from_alleles,
    from_counts,
    is_microsat,
    read_genepop,
    to_alleles,
    to_counts,
    write_genepop,
)

__all__ = [
    "GenepopData",
    "from_alleles",
    "from_counts",
    "is_microsat",
    "read_genepop",
    "to_alleles",
    "to_counts",
    "write_genepop",
]
