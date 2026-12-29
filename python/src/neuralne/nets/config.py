"""Network configuration: each architecture variant is a named, serialisable config."""

from dataclasses import asdict, dataclass, replace
from typing import Any

BRANCHES = ("ld", "locus", "kinship", "scalars")
# Branches that compare samples; used only by temporal designs (ignored for one sample).
TEMPORAL_BRANCHES = ("drift", "cross")


@dataclass(frozen=True)
class NetConfig:
    """Architecture of a posterior network (one-sample, or temporal with `temporal` branches).

    Attributes:
        name: Label used in the model registry and sweep results.
        branches: Summary branches to use, a non-empty subset of `BRANCHES`:
            "ld" (learned LD over sampled locus pairs), "locus" (DeepSets over loci),
            "kinship" (eigen-spectrum of the genomic relationship matrix), "scalars"
            (the summary statistics of ONeSAMP 3.0, Hong et al. 2024). For temporal designs each
            is applied to every sample with shared weights.
        temporal: Branches comparing consecutive samples, a subset of `TEMPORAL_BRANCHES`
            (ignored for one-sample designs): "drift" (per-locus allele-frequency change and
            an Fs'-like statistic modelled on Jorde & Ryman 2007), "cross" (singular values of
            the between-sample relationship matrix).
        ld_channels: Learned per-genotype channels in the LD branch, besides the standardised
            genotype itself (0 = plain r between loci).
        ld_pairs: Approximate number of locus pairs in the LD branch and the scalar r^2.
        ld_block: Loci per block; pairs are all pairs within fixed blocks of loci (see
            `BlockPairs`), so ld_pairs / (ld_block choose 2) blocks are used.
        ld_hidden: Hidden width of the per-pair network.
        ld_out: Output width of the per-pair network (pooled by mean and std).
        locus_hidden: Hidden width of the per-locus network.
        locus_out: Output width of the per-locus network (pooled by mean and max).
        kinship_eigs: Leading eigenvalues of the relationship matrix used (capped at S).
        kinship_out: Output width of the kinship encoder.
        drift_hidden: Hidden width of the per-locus drift network.
        drift_out: Output width of the per-locus drift network (pooled by mean and std).
        cross_svals: Leading singular values of the between-sample relationship matrix used.
        cross_out: Output width of the cross-sample encoder.
        trunk_width: Width of the trunk MLP.
        trunk_depth: Hidden layers in the trunk MLP.
        components: Gaussian components in the mixture posterior on log10 Ne.
        pair_seed: Seed for assigning loci to blocks.
        known_chromosomes: The data's haploid chromosome number is an input (linked training
            over a range of chromosome numbers; the estimate then needs it).
        map_input: Each locus's chromosome and position are inputs (training on the data's
            own linkage map; the estimate then needs the map).
        minor_allele: SNP genotypes are recoded to count each locus's minor allele (pooled
            over the dataset's samples) before the branches see them, so the network gives
            the same estimate however the data count their alleles (loci at exactly 1/2 keep
            the data's coding; see `minor_allele_coding`) (simulations count the
            derived allele, GENEPOP files the larger allele code). Models
            saved before this existed load with it off, as they were trained.
        branch_norm: Each branch's output gets its own LayerNorm before the trunk's, so no
            branch dominates the variance reaching the trunk (kinship and scalar features are
            otherwise about 10x the LD and locus ones).
        centre_on_prior: The mixture components start spread over the training prior's
            log10 range rather than around log10 Ne = 2. Only the
            initialisation changes; `NeNetwork` needs the prior to apply it.
        sample_size_input: Each sample's number of individuals present is an input (log
            scale), for a model trained over a range of sample sizes (`train
            --min-sample-size`, which turns it on).
    """

    name: str = "default"
    branches: tuple[str, ...] = BRANCHES
    temporal: tuple[str, ...] = TEMPORAL_BRANCHES
    ld_channels: int = 4
    ld_pairs: int = 2048
    ld_block: int = 16
    ld_hidden: int = 64
    ld_out: int = 32
    locus_hidden: int = 32
    locus_out: int = 16
    kinship_eigs: int = 16
    kinship_out: int = 16
    drift_hidden: int = 32
    drift_out: int = 16
    cross_svals: int = 16
    cross_out: int = 16
    trunk_width: int = 128
    trunk_depth: int = 2
    components: int = 4
    pair_seed: int = 0
    known_chromosomes: bool = False
    map_input: bool = False
    minor_allele: bool = True
    branch_norm: bool = False
    centre_on_prior: bool = False
    sample_size_input: bool = False

    def __post_init__(self) -> None:
        """Validate the config.

        Raises:
            ValueError: If no or unknown branches are given, or a size is out of range.
        """
        # Accept lists (e.g. from JSON) but store a tuple so the config stays hashable.
        object.__setattr__(self, "branches", tuple(self.branches))
        object.__setattr__(self, "temporal", tuple(self.temporal))
        unknown = set(self.branches) - set(BRANCHES)
        if not self.branches or unknown:
            raise ValueError(
                f"branches must be a non-empty subset of {BRANCHES}, got {self.branches}"
            )
        if set(self.temporal) - set(TEMPORAL_BRANCHES):
            raise ValueError(
                f"temporal must be a subset of {TEMPORAL_BRANCHES}, got {self.temporal}"
            )
        sizes = {
            k: v
            for k, v in asdict(self).items()
            if isinstance(v, int) and not isinstance(v, bool) and k != "pair_seed"
        }
        if self.ld_channels < 0 or any(v < 1 for k, v in sizes.items() if k != "ld_channels"):
            raise ValueError(f"sizes must be >= 1 (ld_channels >= 0), got {sizes}")

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form for JSON metadata.

        Returns:
            The config as a dict (branches as a list).
        """
        out = asdict(self)
        out["branches"] = list(self.branches)
        out["temporal"] = list(self.temporal)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NetConfig":
        """Rebuild a config saved with `to_dict`.

        Args:
            data: Dict from `to_dict`.

        Returns:
            The config. Configs saved before temporal branches existed get the defaults;
            those saved before `minor_allele` existed get it off (their training data were
            not recoded).
        """
        return cls(**{"minor_allele": False, **data})


_DEFAULT = NetConfig()

PRESETS: dict[str, NetConfig] = {
    "default": _DEFAULT,
    # The default network with the chromosome number as an input (linked training).
    "default-knownchr": replace(_DEFAULT, name="default-knownchr", known_chromosomes=True),
    # The default network with each locus's chromosome and position as inputs (known map).
    "default-map": replace(_DEFAULT, name="default-map", map_input=True),
    # Variants, off by default.
    "default-branchnorm": replace(_DEFAULT, name="default-branchnorm", branch_norm=True),
    "default-centred": replace(_DEFAULT, name="default-centred", centre_on_prior=True),
    "small": replace(
        _DEFAULT,
        name="small",
        ld_channels=2,
        ld_pairs=1024,
        ld_hidden=32,
        ld_out=16,
        locus_hidden=16,
        locus_out=8,
        kinship_eigs=8,
        kinship_out=8,
        drift_hidden=16,
        drift_out=8,
        cross_svals=8,
        cross_out=8,
        trunk_width=64,
    ),
    "large": replace(
        _DEFAULT,
        name="large",
        ld_channels=8,
        ld_pairs=4096,
        ld_hidden=128,
        ld_out=64,
        locus_hidden=64,
        locus_out=32,
        kinship_eigs=32,
        kinship_out=32,
        drift_hidden=64,
        drift_out=32,
        cross_svals=32,
        cross_out=32,
        trunk_width=256,
        trunk_depth=3,
    ),
}


def preset(name: str) -> NetConfig:
    """A named preset, or an ablation of one: "default-no-ld" drops the LD branch.

    Temporal branches are dropped the same way ("default-no-drift").

    Args:
        name: Preset name, optionally followed by "-no-<branch>" one or more times.

    Returns:
        The config.

    Raises:
        KeyError: If the preset or a dropped branch is unknown.
    """
    base, *dropped = name.split("-no-")
    if base not in PRESETS:
        raise KeyError(f"unknown preset {base!r}; choose from {sorted(PRESETS)}")
    config = PRESETS[base]
    for branch in dropped:
        if branch in config.branches:
            config = replace(config, branches=tuple(b for b in config.branches if b != branch))
        elif branch in config.temporal:
            config = replace(config, temporal=tuple(b for b in config.temporal if b != branch))
        else:
            raise KeyError(f"cannot drop {branch!r}: not among {config.branches + config.temporal}")
    return replace(config, name=name)
