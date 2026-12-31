"""GENEPOP files: read and write diploid genotypes for the GENEPOP program (Rousset 2008).

Layout: a title line; locus names, one per line or comma-separated on one line; then one block
per population, each starting with a line "Pop" (any case), holding lines
"individual name , genotype genotype ...". A genotype is two alleles written with 2 or 3 digits
each ("0102", "102105"); "0000" (or "000000") is missing, and so is a genotype with one allele 0
("0200"). Several input files of real data (NeEstimator, ONeSAMP) use this format; ONeSAMP 3.0
needs SNP alleles coded as bases (A=01, C=02, G=03, T=04), so SNPs are written as 01/02 (A/C).

Alleles are kept as integer codes (0 = missing), so the same structures carry microsatellites.
`to_counts` turns biallelic loci into the 0/1/2 matrices the estimators take; a file with any
locus of more than two alleles is microsatellite data (`is_microsat`), read with `to_alleles`
as (n, L, 2) allele codes with -1 = missing.
"""

import codecs
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# "Pop" alone, or followed by whitespace and a label (some programs write "Pop 1"); a locus
# named e.g. "pop1" does not match.
_POP = re.compile(r"^\s*pop(\s.*)?$", re.IGNORECASE)
SNP_CODES = (1, 2)  # allele codes for SNPs: reference "A" (01) and alternative "C" (02)


@dataclass
class GenepopData:
    """Genotypes of one GENEPOP file.

    Attributes:
        title: First line of the file.
        loci: Locus names, in column order.
        populations: Per population (block), a (n_i, L, 2) int array of allele codes, 0 = missing.
        names: Per population, the individuals' names.
        microsat: Whether the loci are microsatellites; None to tell from the alleles. Set for
            part of a file, which may show fewer alleles than the whole.
    """

    title: str
    loci: list[str]
    populations: list[np.ndarray]
    names: list[list[str]]
    microsat: bool | None = None


def _parse_genotype(token: str, path: Path, line_no: int) -> tuple[int, int]:
    """Split one genotype token into two allele codes.

    Args:
        token: 4 or 6 digits.
        path: File, for error messages.
        line_no: Line number, for error messages.

    Returns:
        The two allele codes, both 0 if either allele is missing.

    Raises:
        ValueError: If the token is not 4 or 6 digits.
    """
    if not token.isdigit() or len(token) not in (4, 6):
        raise ValueError(f"{path}:{line_no}: genotype {token!r} is not 4 or 6 digits, "
                         "for two alleles (haploid data can't be used)")  # fmt: skip
    half = len(token) // 2
    a, b = int(token[:half]), int(token[half:])
    # Genepop files may hold a genotype of which only one allele is known. It can't be used.
    return (a, b) if a and b else (0, 0)


def read_text(path: Path) -> str:
    """The text of a file in UTF-8, UTF-16 or, failing those, Windows' Western European encoding.

    Args:
        path: The file.

    Returns:
        Its text, without a byte-order mark. Bytes that mean nothing in any of them are replaced.
    """
    raw = path.read_bytes()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):  # Excel's "Unicode text"
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_genepop(path: str | Path) -> GenepopData:
    """Read a GENEPOP file.

    Args:
        path: The file.

    Returns:
        Its contents.

    Raises:
        ValueError: If the file has no locus names or populations, a population is empty, or
            a line is malformed.
    """
    path = Path(path)
    lines = read_text(path).splitlines()
    if not lines:
        raise ValueError(f"{path} is empty")
    title, loci, i = lines[0].strip(), [], 1
    while i < len(lines) and not _POP.match(lines[i]):
        loci += [name.strip() for name in lines[i].split(",") if name.strip()]
        i += 1
    if i == len(lines):
        raise ValueError(f"{path} has no 'Pop' line")
    if not loci:
        raise ValueError(
            f"{path}: no locus names between the title (line 1) and the first 'Pop' line"
        )
    populations, names = [], []
    for line_no, line in enumerate(lines[i:], start=i + 1):
        if _POP.match(line):
            populations.append([])
            names.append([])
            continue
        if not line.strip():
            continue
        name, sep, genotypes = line.partition(",")
        if not sep:
            raise ValueError(f"{path}:{line_no}: missing ',' after the individual's name")
        tokens = genotypes.split()
        if len(tokens) != len(loci):
            raise ValueError(f"{path}:{line_no}: {len(tokens)} genotypes for {len(loci)} loci")
        populations[-1].append([_parse_genotype(t, path, line_no) for t in tokens])
        names[-1].append(name.strip())
    if any(not p for p in populations):
        raise ValueError(f"{path} has an empty population (a 'Pop' line with no individuals)")
    arrays = [np.array(p, dtype=np.int16).reshape(len(p), len(loci), 2) for p in populations]
    logger.info(
        "Read %s: %d loci, %d population(s) with %s individuals",
        path,
        len(loci),
        len(arrays),
        [len(a) for a in arrays],
    )
    return GenepopData(title, loci, arrays, names)


def write_genepop(path: str | Path, data: GenepopData) -> Path:
    """Write a GENEPOP file (2 digits per allele, or 3 if any code exceeds 99).

    Args:
        path: Output file.
        data: Genotypes to write.

    Returns:
        The path written.

    Raises:
        ValueError: If shapes or names don't match the loci, or a name contains ',' or a
            line break (it would not read back).
    """
    path = Path(path)
    largest = max((int(p.max()) for p in data.populations if p.size), default=0)
    digits = 2 if largest <= 99 else 3
    out = [data.title.replace("\n", " "), *data.loci]
    for alleles, names in zip(data.populations, data.names, strict=True):
        if alleles.shape[1:] != (len(data.loci), 2) or len(names) != len(alleles):
            raise ValueError("population shape or names do not match the loci")
        if any("," in name or "\n" in name for name in names):
            raise ValueError("individual names must not contain ',' or line breaks")
        out.append("Pop")
        for name, row in zip(names, alleles, strict=True):
            genotypes = " ".join(f"{a:0{digits}d}{b:0{digits}d}" for a, b in row)
            # No space before the comma: programs that split at spaces would take it for a genotype.
            out.append(f"{name}, {genotypes}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    logger.info("Wrote %s: %d loci, %d population(s)", path, len(data.loci), len(data.populations))
    return path


def from_counts(
    samples: list[np.ndarray],
    loci: list[str] | None = None,
    title: str = "neuralne genotypes",
    names: list[list[str]] | None = None,
) -> GenepopData:
    """GENEPOP data from 0/1/2 SNP matrices (count of the alternative allele, -1 missing).

    Args:
        samples: One (S_i, L) matrix per sample; each becomes a population.
        loci: Locus names (default "loc1", "loc2", ...).
        title: Title line.
        names: Individual names per sample (default "s<k>_<i>").

    Returns:
        GENEPOP data with SNP alleles coded 01 (reference) and 02 (alternative).
    """
    n_loci = samples[0].shape[1]
    ref, alt = SNP_CODES
    populations = []
    for sample in samples:
        g = np.asarray(sample)
        first = np.where(g >= 2, alt, ref)  # 0 -> ref/ref, 1 -> ref/alt, 2 -> alt/alt
        second = np.where(g >= 1, alt, ref)
        alleles = np.stack([first, second], -1).astype(np.int16)
        alleles[g < 0] = 0
        populations.append(alleles)
    return GenepopData(
        title,
        loci or [f"loc{j + 1}" for j in range(n_loci)],
        populations,
        names or [[f"s{k + 1}_{i + 1}" for i in range(len(s))] for k, s in enumerate(samples)],
    )


def is_microsat(data: GenepopData) -> bool:
    """Whether any locus has more than two allele codes (microsatellites, not SNPs).

    Args:
        data: GENEPOP data.

    Returns:
        True for multi-allelic data.
    """
    if data.microsat is not None:
        return data.microsat
    pooled = np.concatenate([p.reshape(-1, len(data.loci), 2) for p in data.populations])
    if any(len(np.setdiff1d(np.unique(pooled[:, j]), [0])) > 2 for j in range(len(data.loci))):
        return True
    # SNP files code alleles 1-4 (or 1-2); larger codes look like repeat sizes, so a
    # low-diversity microsat file with at most two alleles per locus is worth flagging.
    if pooled.max() > 4:
        logger.warning("Every locus has at most two alleles, so the data are read as SNPs, but "
                       "allele codes up to %d look like microsatellite repeat sizes",
                       int(pooled.max()))  # fmt: skip
    return False


def to_alleles(data: GenepopData) -> list[np.ndarray]:
    """Allele-code arrays for microsatellite estimation.

    Args:
        data: GENEPOP data.

    Returns:
        One (n_i, L, 2) int16 array per population, -1 = missing (both alleles of a genotype
        with a 0 code, so a half-missing genotype counts as missing).
    """
    out = []
    for alleles in data.populations:
        codes = alleles.astype(np.int16)
        codes[(codes == 0).any(-1)] = -1
        out.append(codes)
    return out


def from_alleles(
    samples: list[np.ndarray],
    loci: list[str] | None = None,
    title: str = "neuralne microsatellites",
    names: list[list[str]] | None = None,
) -> GenepopData:
    """GENEPOP data from allele-code arrays (e.g. simulated repeat numbers).

    Args:
        samples: One (S_i, L, 2) array per sample, codes 1-999, -1 = missing.
        loci: Locus names (default "loc1", "loc2", ...).
        title: Title line.
        names: Individual names per sample (default "s<k>_<i>").

    Returns:
        GENEPOP data (missing written as 0).

    Raises:
        ValueError: If a code is outside 1-999 (GENEPOP allows at most 3 digits).
    """
    populations = []
    for sample in samples:
        codes = np.asarray(sample).astype(np.int16)
        called = codes[codes != -1]
        if called.size and (called.min() < 1 or called.max() > 999):
            raise ValueError("allele codes must be 1-999 (-1 for missing)")
        populations.append(np.where(codes == -1, 0, codes))
    n_loci = samples[0].shape[1]
    return GenepopData(
        title,
        loci or [f"loc{j + 1}" for j in range(n_loci)],
        populations,
        names or [[f"s{k + 1}_{i + 1}" for i in range(len(s))] for k, s in enumerate(samples)],
    )


def to_counts(data: GenepopData) -> list[np.ndarray]:
    """0/1/2 matrices from biallelic GENEPOP data, counting each locus's larger allele code.

    The counted allele is the larger of the two codes seen at a locus across all populations,
    so the result is the same however the file orders populations. A locus with a single
    allele is all 0 (monomorphic, whichever allele it is); missing genotypes are -1.

    Args:
        data: GENEPOP data with at most two alleles per locus.

    Returns:
        One (n_i, L) int8 matrix per population.

    Raises:
        ValueError: If a locus has more than two alleles (e.g. microsatellites).
    """
    pooled = np.concatenate([p.reshape(-1, len(data.loci), 2) for p in data.populations])
    counted = np.full(len(data.loci), -1, dtype=np.int16)  # -1 matches nothing: all 0
    for j in range(len(data.loci)):
        codes = np.unique(pooled[:, j])
        codes = codes[codes > 0]
        if len(codes) > 2:
            raise ValueError(
                f"locus {data.loci[j]!r} has {len(codes)} alleles: microsatellite data, read it "
                "with `to_alleles` (SNP estimators need biallelic loci)"
            )
        if len(codes) == 2:
            counted[j] = codes.max()
    out = []
    for alleles in data.populations:
        counts = (alleles == counted[None, :, None]).sum(-1).astype(np.int8)
        counts[alleles[..., 0] == 0] = -1
        out.append(counts)
    return out
