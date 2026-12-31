"""Ideal two-sex Wright-Fisher simulator for training data, matching ONeSAMP 3.0's populations.

Model (Hong et al. 2024, G3 14:jkae153, after Tallmon et al. 2004)
- Diploid population of constant size N (rounded to an even number) with two allogamous sexes in
  equal numbers: individuals 0..N/2-1 of each generation are the female breeders and N/2..N-1 the
  male breeders. Each offspring has a mother drawn uniformly from the females and a father from
  the males (random mating, no selfing), so realized Ne is about N + 0.5.
- Biallelic, unlinked loci: each gamete takes either parental haplotype independently at every
  locus (free recombination). For the linkage test scenario (`chromosomes` > 0) loci instead
  sit at random positions on a genetic map and gametes cross over (`simulate.linkage`).
- Founders (generation 0) are drawn from a coalescent (standard neutral) allele-frequency
  distribution: the population frequency of a locus is i / 2N with P(i) proportional to 1/i,
  i = 1..2N-1 (Fu 1995, eq. 1 with n = 2N; Fu credits Ewens 1979), and founder
  haplotypes are drawn independently with that frequency (Hardy-Weinberg and linkage
  equilibrium). That draw is itself a generation of drift, so these
  founders are one generation on from those of `simulate.linkage`, which are the coalescent's own
  sample. ONeSAMP also draws theta ~ U(4.8e-5, 4.8e-3), but for so small a
  per-locus theta it only sets the chance that a locus segregates; since loci are kept only if
  polymorphic, theta drops out and the 1/i spectrum is all that remains.
- Migration test scenario (`migration`, `pulse` > 0): the population is one deme fed by a
  migrant pool (an infinite-island model). At each locus the pool has a neutral-spectrum
  frequency p and the deme's founders a frequency drawn from Beta(p(1-F)/F, (1-p)(1-F)/F), so the
  deme starts F_ST = F diverged from the pool. That is Wright's (1931, p. 126) distribution under
  migration, written in terms of F as Balding & Nichols (1995, eq. 8) do; F defaults to the
  island-model equilibrium 1 / (1 + 4 N m), for small m (Wright 1931, p. 128). In every
  generation a fraction m of individuals, drawn at random, are immigrants with pool haplotypes
  (Hardy-Weinberg, linkage equilibrium); a pulse adds a further fraction in the generation before
  the first sample. Immigrants breed like residents, and
  sampled generations include them, so mixture LD from divergent migrants reaches the sample
  (Waples & England 2011). Truth is the local realized Ne:
  `realized_ne` over the locally born offspring only.
- Size-change test scenario (`growth` or `crash`): the number of breeders changes
  over time while training assumes it constant. The drawn N is the size of the last sample's
  parents, which are the (since + 1)-th generation after the change: from the change on, the
  size is multiplied by 1 + growth every generation (slow growth or decline), or the
  generations before it are 1 / crash times larger (a one-generation crash). Before the change
  the size is constant for t ~ U{2..8} generations, as in training (so the whole simulation can
  be a few generations longer than a training one: the change comes on top). The truth keeps its
  definition (realized Ne of the parents; harmonic mean over the transitions between samples,
  Waples 2005; which transitions under Plan II, see `target_ne`).
- The first sample is taken t ~ U{2..8} generations after the founders (ONeSAMP's duration prior),
  then later samples follow the design's gaps, so a temporal dataset simulates t + sum(gaps)
  generations in all. A sampled generation holds max(N, S_i) individuals
  (think juveniles before mortality), so S may exceed N; the extra individuals can be sampled
  but never breed. Sampling is non-destructive.
- Sampling plans (Nei & Tajima 1981; Waples 1989, Fig. 1; Jorde & Ryman 2007), the temporal
  methods' two ways of sampling. Plan I (default, as above): the sample is drawn from the
  generation's individuals, who are also the breeders, so later samples hold their offspring
  (sampling after reproduction, or non-destructive and returned). Plan II (`sampling_plan="II"`):
  each sample is S_i extra offspring of the previous generation's breeders, who never breed
  (sampling before reproduction, destructive): Waples's independent binomial draw from the
  gamete pool, so no sampled individual is a parent of a later one. The truth is still realized Ne
  of the breeders (the extra offspring are left out of the offspring counts), but for samples over
  time usually over the transitions one generation earlier: see `target_ne`.

Targets are realized, not nominal, Ne (Waples & Faulkner 2009, Mol Ecol 18:1834): realized Ne
varies around N between generations, so each transition's
demographic Ne is computed from the pedigree as Ne = (k N - 2) / (k - 1 + Vk / k) + 0.5 (Waples
2006, eq. 11). The original is Crow & Denniston's (1988) inbreeding effective number for separate
sexes (eq. 2), without the 0.5, which Waples adds because the ideal population allows selfing. Here
k and Vk are the mean and variance (divisor N) of the number of offspring of each of the N breeders
(k = 2 at constant size).
- One sample: realized Ne of the parents that produced the sampled generation.
- Several samples: harmonic mean of realized Ne over the transitions between the first and
  last sample, or under Plan II between their parents if those are equally many (Ne is only ever
  averaged harmonically).

Implementation
The pedigree (who is whose parent, every generation) is drawn once per dataset; alleles are
then passed down it for chunks of loci until exactly L loci pass the filters. Loci on one
pedigree share its LD signal, so topping up with extra chunks is statistically identical to
simulating all loci at once. Haplotypes are bit-packed, 64 loci per uint64 word, so passing
on a gamete is one bitwise select per word (about 4-9x faster than one byte per locus).
"""

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field, replace

import numpy as np

from neuralne.design import SamplingDesign
from neuralne.simulate.filters import add_het_artifact, add_missing, passing_loci
from neuralne.simulate.linkage import (
    LinkageMap,
    gamete_choice,
    place_loci,
    place_on_map,
    sample_genotypes,
)
from neuralne.simulate.missingness import apply_missingness, draw_individuals, pattern_rate
from neuralne.simulate.prior import LogUniformPrior
from neuralne.stats import harmonic_mean
from neuralne.timing import TimingRecord, timed

logger = logging.getLogger(__name__)

# Warn when a dataset needs more than this many simulated loci per kept locus (tiny samples
# from tiny populations need up to about 8 with the defaults; the hard limit is max_loci_factor).
LOW_PASS_RATE_FACTOR = 10
LINKED_FIRST_PASS_RATE = 0.25  # first-chunk guess for linked loci (about the MAF 0.05 rate)
SAMPLING_PLANS = ("I", "II")  # the temporal methods' sampling plans (module docstring)


MAP_BUDGET = 5  # times max_loci_factor, for loci on a known map


class SimulationError(RuntimeError):
    """Raised when a dataset cannot reach the requested number of passing loci."""


@dataclass(frozen=True)
class SimulatorConfig:
    """Settings of the basic simulator (all provisional).

    Attributes:
        duration: Inclusive range of generations from the founders to the first sample, drawn
            uniformly per dataset (ONeSAMP: 2-8). Use (t, t) for a fixed number.
        maf: Minimum minor-allele frequency (pooled over samples) for a locus to be kept. The
            default 0 keeps every locus polymorphic in the sample and applies no threshold
            (no filtering); a threshold is for comparison scenarios.
        missing_rate: Per-genotype probability of a missing call (0 = ideal data).
        missing_range: If set, (low, high): each dataset draws its own missing rate from
            U(low, high) instead (one model for data of any rate in the range); `missing_rate`
            must then be left at 0.
        missing_individuals: If set, missingness follows the data's own pattern (logistic
            model, `simulate.missingness`): each sample's fitted individual
            effects, resampled per dataset. `missing_rate` and `missing_range` must be left
            unset; `missing_loci` holds the locus effects.
        missing_loci: Fitted locus effects of that model.
        min_call_rate: Minimum fraction of called individuals per sample for a locus.
        max_loci_factor: Give up after simulating this many times n_loci loci.
        chromosomes: Haploid chromosome number for physically linked loci; 0 (default) means
            unlinked loci, as in training.
        chromosome_range: If set, (low, high): each dataset draws its haploid chromosome
            number log-uniformly from the integers low..high instead (one NPE model averaged
            over a plausible range of genomes); `chromosomes` must then be left at 0.
        chromosome_morgans: Genetic length of each chromosome in Morgans (when linked).
        map_chromosome: The data's known map (empty = none): each data
            locus's chromosome index, sorted (`linkage.genome_fields` builds the map fields).
            Candidate loci are then placed on this map and each dataset keeps the data's
            number of loci per chromosome. Needs coalescent founders; `chromosomes` is set to
            the map's chromosome count.
        map_position: Each data locus's position in Morgans, or empty when only each
            locus's chromosome is known.
        map_lengths: Each chromosome's length in Morgans.
        founders: "independent" (default, as in training: neutral frequencies, linkage
            equilibrium) or "coalescent" (linked loci only: msprime traces the sampled genomes
            back through the pedigree and the coalescent history above the founders;
            `simulate.linkage.sample_genotypes`).
        founder_scale: Independent founders take the neutral spectrum of a population this
            many times N (1 = training). Above 1 mimics a recent decline (more rare alleles
            than N would hold), below 1 a recent expansion: a misspecification test of NPE's
            assumed founder spectrum.
        founder_power: Independent founders draw allele counts i with P(i) proportional to
            1/i**founder_power (1 = the neutral spectrum, as in training). Above 1 gives an
            excess of rare variants of another shape, which rescaling cannot make: a
            misspecification test.
        migration: Fraction m of each generation that are immigrants from the migrant pool
            (migration test scenario; 0 = closed population, as in training).
        pulse: Extra fraction of immigrants in the generation before the first sample (a
            pulse of migrants; 0 = none).
        migrant_fst: F_ST between the deme's founders and the migrant pool; None uses the
            island-model equilibrium 1 / (1 + 4 N m). Needed when only `pulse` is set.
        theta: Microsatellite designs only: inclusive range of the founders' theta = 4 N* mu,
            drawn uniformly per dataset (Tallmon et al. 2008: 2-12; `simulate.microsat`).
        life_table: Age-structure scenario, whose simulator is not part of this package: name of
            a life table; "" (default) = discrete generations, as in training. The
            truth is then the realized Ne of that simulator's pedigree, and `duration`
            counts generations.
        sampling: Age-structure scenario: which individuals a sample is drawn from, "cohort"
            (one season's newborns), "adults" or "all" ages.
        burn_in: Age-structure scenario: generations added before the first sample, so founders
            of long-lived species have died before sampling (datasets record how many were
            still available, `AgeStructuredDataset.founders_available`).
        growth: Size-change scenario: fractional change in the number of breeders per
            generation from the change on (e.g. 0.1 grows 10% a generation, -0.1 declines);
            0 = constant size, as in training.
        crash: Size-change scenario: the size is multiplied by this factor (0 < crash < 1)
            once, at the change; 0 = no crash.
        since: Size-change scenario: generations from the change to the parents of the last
            sample (0 = the last sample's parents are the first generation after it).
        min_sample_size: If > 0, each dataset draws each sample's size uniformly from
            min(min_sample_size, S_i)..S_i, the design's S_i being the largest, and is
            simulated at those sizes (so its loci pass the filters in the individuals it
            has); training pads the rest as absent individuals. One model then serves a range
            of sample sizes. 0 = the design's sizes.
        het_artifact_loci: Genotype-artifact test scenario:
            fraction of loci at which the last sample's rarer allele is called heterozygous
            in individuals without it (`filters.add_het_artifact`).
            The truth is unchanged. 0 = off.
        het_artifact_rate: Probability that a common homozygote at an affected locus is
            called heterozygous.
        sampling_plan: "I" (default: sampled individuals are among the breeders) or "II"
            (sampled individuals are extra offspring who never breed); see the module
            docstring. Plan II is not modelled for age-structured populations.
    """

    duration: tuple[int, int] = (2, 8)
    maf: float = 0.0
    missing_rate: float = 0.0
    missing_range: tuple[float, float] | None = None
    missing_individuals: tuple[tuple[float, ...], ...] = ()
    missing_loci: tuple[float, ...] = ()
    min_call_rate: float = 0.5
    max_loci_factor: int = 50
    chromosomes: int = 0
    chromosome_range: tuple[int, int] | None = None
    chromosome_morgans: float = 1.0
    map_chromosome: tuple[int, ...] = ()
    map_position: tuple[float, ...] = ()
    map_lengths: tuple[float, ...] = ()
    founders: str = "independent"
    founder_scale: float = 1.0
    founder_power: float = 1.0
    migration: float = 0.0
    pulse: float = 0.0
    migrant_fst: float | None = None
    theta: tuple[float, float] = (2.0, 12.0)
    life_table: str = ""
    sampling: str = "all"
    burn_in: int = 0
    growth: float = 0.0
    crash: float = 0.0
    since: int = 0
    min_sample_size: int = 0
    het_artifact_loci: float = 0.0
    het_artifact_rate: float = 0.35
    sampling_plan: str = "I"

    def __post_init__(self) -> None:
        """Validate settings that filters do not check themselves.

        Raises:
            ValueError: If the duration range, max_loci_factor, linkage, founder or
                migration settings are invalid or combined in ways not supported.
        """
        object.__setattr__(self, "duration", tuple(self.duration))  # lists from JSON
        object.__setattr__(self, "theta", tuple(float(t) for t in self.theta))
        if not 1 <= self.duration[0] <= self.duration[1]:
            raise ValueError(f"duration must satisfy 1 <= low <= high, got {self.duration}")
        if self.max_loci_factor < 1:
            raise ValueError("max_loci_factor must be >= 1")
        if self.burn_in < 0:
            raise ValueError(f"burn_in must be >= 0, got {self.burn_in}")
        if self.chromosomes < 0 or self.chromosome_morgans <= 0:
            raise ValueError("need chromosomes >= 0 and chromosome_morgans > 0")
        for name in ("map_chromosome", "map_position", "map_lengths"):
            object.__setattr__(self, name, tuple(getattr(self, name)))  # lists from JSON
        if self.map_chromosome or self.map_position or self.map_lengths:
            self._check_map()
        if self.founders not in ("independent", "coalescent"):
            raise ValueError(f"founders must be 'independent' or 'coalescent', got {self.founders}")
        if self.chromosome_range is not None:
            low, high = map(int, self.chromosome_range)
            object.__setattr__(self, "chromosome_range", (low, high))  # lists from JSON
            if not 1 <= low < high or self.chromosomes:
                raise ValueError(
                    "chromosome_range needs 1 <= low < high and chromosomes left at 0, got "
                    f"{self.chromosome_range} with chromosomes {self.chromosomes}"
                )
        if self.founders == "coalescent" and not self.linked:
            raise ValueError("coalescent founders need linked loci (chromosomes > 0)")
        if self.founder_scale <= 0:
            raise ValueError(f"founder_scale must be > 0, got {self.founder_scale}")
        if self.founder_power <= 0:
            raise ValueError(f"founder_power must be > 0, got {self.founder_power}")
        if self.custom_founders and self.founders == "coalescent":
            raise ValueError("founder_scale and founder_power apply to independent founders only")
        if not (0 <= self.migration < 1 and 0 <= self.pulse < 1):
            raise ValueError(f"need 0 <= migration, pulse < 1, got {self.migration}, {self.pulse}")
        if self.migrant_fst is not None and not 0 < self.migrant_fst < 1:
            raise ValueError(f"migrant_fst must be in (0, 1), got {self.migrant_fst}")
        if self.migrant_fst is not None and not self.migrates:
            raise ValueError("migrant_fst needs migration or a pulse")
        if self.migrates:
            if self.linked or self.custom_founders:
                raise ValueError(
                    "migration is not combined with linkage, founder_scale or founder_power"
                )
            if self.migration == 0 and self.migrant_fst is None:
                raise ValueError("a pulse without migration needs migrant_fst")
            if self.pulse and self.duration[0] < 2:
                raise ValueError("a pulse needs at least 2 generations before the first sample")
        if not 0 < self.theta[0] <= self.theta[1]:
            raise ValueError(f"theta must satisfy 0 < low <= high, got {self.theta}")
        if self.min_sample_size == 1 or self.min_sample_size < 0:
            raise ValueError(f"min_sample_size must be 0 (off) or >= 2, got {self.min_sample_size}")
        if self.life_table:
            # Imported here: age_structure imports this module, so a top-level import cycles.
            from neuralne.simulate.age_structure import SAMPLINGS, life_table_by_name

            life_table_by_name(self.life_table)  # raises for an unknown name
            if self.sampling not in SAMPLINGS:
                raise ValueError(f"sampling must be one of {SAMPLINGS}, got {self.sampling!r}")
            if self.linked or self.migrates or self.custom_founders:
                raise ValueError(
                    "age structure is not combined with linkage, migration, founder_scale or "
                    "founder_power"
                )
        elif self.sampling != "all" or self.burn_in:
            raise ValueError(
                "sampling and burn_in apply to age-structured populations (life_table) only"
            )
        self._check_size_change()
        self._check_het_artifact()
        if self.sampling_plan not in SAMPLING_PLANS:
            raise ValueError(
                f"sampling_plan must be one of {SAMPLING_PLANS}, got {self.sampling_plan!r}"
            )
        if self.sampling_plan == "II" and self.life_table:
            raise ValueError("sampling plan II is not modelled for age-structured populations")
        if not 0 <= self.missing_rate < 1:
            raise ValueError(f"missing_rate must be in [0, 1), got {self.missing_rate}")
        self._check_missing_pattern()
        if self.missing_range is not None:
            low, high = map(float, self.missing_range)
            object.__setattr__(self, "missing_range", (low, high))  # lists from JSON
            if not 0 <= low < high < 1 or self.missing_rate:
                raise ValueError(
                    "missing_range needs 0 <= low < high < 1 and missing_rate left at 0, got "
                    f"{self.missing_range} with missing_rate {self.missing_rate}"
                )

    def _check_missing_pattern(self) -> None:
        """Validate the fitted missingness pattern (stored as tuples, also from JSON lists).

        Raises:
            ValueError: If only one of individual and locus effects is given, or a pattern is
                combined with a missing rate or range, or with age structure.
        """
        individuals = tuple(tuple(float(x) for x in sample) for sample in self.missing_individuals)
        object.__setattr__(self, "missing_individuals", individuals)
        object.__setattr__(self, "missing_loci", tuple(float(x) for x in self.missing_loci))
        if bool(individuals) != bool(self.missing_loci):
            raise ValueError("missing_individuals and missing_loci go together")
        if individuals and (self.missing_rate or self.missing_range is not None):
            raise ValueError("a fitted missingness pattern replaces missing_rate and missing_range")
        if individuals and self.life_table:
            raise ValueError("a fitted missingness pattern is not combined with age structure")

    @property
    def has_missing_pattern(self) -> bool:
        """Whether missingness follows a pattern fitted to data (not a uniform rate)."""
        return bool(self.missing_individuals)

    def _check_het_artifact(self) -> None:
        """Validate the genotype-artifact scenario.

        Raises:
            ValueError: If the fraction or rate is outside [0, 1], or the artifact is combined
                with age structure (its own simulation path).
        """
        if not (0 <= self.het_artifact_loci <= 1 and 0 <= self.het_artifact_rate <= 1):
            raise ValueError(
                "het_artifact_loci and het_artifact_rate must be in [0, 1], got "
                f"{self.het_artifact_loci}, {self.het_artifact_rate}"
            )
        if self.het_artifact and self.life_table:
            raise ValueError("the genotype artifact is not combined with age structure")

    @property
    def het_artifact(self) -> bool:
        """Whether the genotype-artifact scenario is on."""
        return self.het_artifact_loci > 0 and self.het_artifact_rate > 0

    def _check_size_change(self) -> None:
        """Validate the size-change settings.

        Raises:
            ValueError: If growth, crash or since are out of range, both a growth rate and a
                crash are set, since is set without either, or a size change is combined with
                linkage, migration, age structure, founder_scale or founder_power.
        """
        if self.growth <= -1:
            raise ValueError(f"growth must be > -1, got {self.growth}")
        if not 0 <= self.crash < 1:
            raise ValueError(f"crash must be in [0, 1) (0 = none), got {self.crash}")
        if self.since < 0:
            raise ValueError(f"since must be >= 0, got {self.since}")
        if self.growth and self.crash:
            raise ValueError("give a growth rate or a crash, not both")
        if self.since and not self.changes_size:
            raise ValueError("since needs growth or crash")
        if self.changes_size and (
            self.linked or self.migrates or self.life_table or self.custom_founders
        ):
            raise ValueError(
                "a size change is not combined with linkage, migration, age structure, "
                "founder_scale or founder_power"
            )

    @property
    def custom_founders(self) -> bool:
        """Whether the founders' spectrum differs from training's (scale or power).

        Returns:
            True if founder_scale or founder_power is not 1.
        """
        return self.founder_scale != 1 or self.founder_power != 1

    @property
    def changes_size(self) -> bool:
        """Whether the population size changes over time (growth or a crash)."""
        return bool(self.growth or self.crash)

    def _check_map(self) -> None:
        """Normalise and validate the known-map fields, and set `chromosomes` from them.

        Raises:
            ValueError: If the map is malformed or combined with a chromosome range or
                independent founders.
        """
        chromosome = tuple(int(c) for c in self.map_chromosome)  # lists from JSON
        position = tuple(float(x) for x in self.map_position)
        lengths = tuple(float(x) for x in self.map_lengths)
        for name, value in zip(("map_chromosome", "map_position", "map_lengths"),
                               (chromosome, position, lengths), strict=True):  # fmt: skip
            object.__setattr__(self, name, value)
        if not chromosome or not lengths:
            raise ValueError("a known map needs map_chromosome and map_lengths")
        n_chromosomes = len(lengths)
        if list(chromosome) != sorted(chromosome) or set(chromosome) != set(range(n_chromosomes)):
            raise ValueError("map_chromosome must be sorted indices covering 0..C-1 (C lengths)")
        if self.chromosome_range is not None or self.chromosomes not in (0, n_chromosomes):
            raise ValueError("a known map sets the chromosome number: leave chromosomes at 0")
        if self.founders != "coalescent":
            raise ValueError("a known map needs coalescent founders")
        if position:
            pos, chrom = np.array(position), np.array(chromosome)
            ends = np.array(lengths)[chrom]
            same = chrom[1:] == chrom[:-1]
            if len(position) != len(chromosome) or (pos < 0).any() or (pos > ends).any():
                raise ValueError("map_position needs one position per locus, within 0..length")
            if (np.diff(pos)[same] < 0).any():
                raise ValueError("map_position must ascend within each chromosome")
        elif min(lengths) <= 0:
            raise ValueError("map_lengths must be > 0 without positions")
        object.__setattr__(self, "chromosomes", n_chromosomes)

    @property
    def has_map(self) -> bool:
        """Whether the data's own map is known (chromosomes, maybe positions)."""
        return bool(self.map_chromosome)

    @property
    def linked(self) -> bool:
        """Whether loci are physically linked (a fixed chromosome number or a range)."""
        return bool(self.chromosomes or self.chromosome_range)

    @property
    def linkage_label(self) -> str:
        """Linkage setting as used in registry folders and method labels ('' if unlinked)."""
        if self.has_map:
            # One folder per map: what it holds and a short hash of the map fields.
            fields = [self.map_chromosome, self.map_position, self.map_lengths]
            digest = hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:10]
            kind = "positions" if self.map_position else "chromosomes"
            return f"map-{kind}-{digest}"
        if self.chromosome_range is not None:
            label = f"chr{self.chromosome_range[0]}-{self.chromosome_range[1]}"
        elif self.chromosomes:
            label = f"chr{self.chromosomes}"
        else:
            return ""
        return label if self.chromosome_morgans == 1 else f"{label}x{self.chromosome_morgans:g}M"

    @property
    def sample_size_label(self) -> str:
        """Sample-size range as used in registry folders and method labels ('' if none)."""
        return f"minS{self.min_sample_size}" if self.min_sample_size else ""

    @property
    def plan_label(self) -> str:
        """Sampling plan as used in registry folders, cell keys and method labels ('' for I)."""
        return "planII" if self.sampling_plan == "II" else ""

    @property
    def migrates(self) -> bool:
        """Whether any immigrants arrive (migration or a pulse)."""
        return self.migration > 0 or self.pulse > 0

    @property
    def age_label(self) -> str:
        """Age-structure setting as used in registry folders and method labels ('' if none)."""
        if not self.life_table:
            return ""
        label = f"age-{self.life_table}-{self.sampling}"
        return label + (f"-burn{self.burn_in}" if self.burn_in else "")

    @property
    def missing_label(self) -> str:
        """Missing-data setting as used in registry folders and method labels ('' if none)."""
        if self.has_missing_pattern:
            # One folder per fitted pattern: a short hash of its effects.
            fields = [self.missing_individuals, self.missing_loci]
            digest = hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:10]
            return f"missingdata-{digest}"
        if self.missing_range is not None:
            return f"missing{self.missing_range[0]:g}-{self.missing_range[1]:g}"
        return f"missing{self.missing_rate:g}" if self.missing_rate else ""

    def covers_missing_rate(self, rate: float) -> bool:
        """Whether data with this missing-call rate are within the training setting.

        Args:
            rate: Observed missing-call rate of a dataset.

        Returns:
            True if the rate lies in the training range (with sampling slack), or is close to
            the fixed training rate.
        """
        # Slack for sampling noise in an observed rate: NPE is badly biased off its training
        # rate, but a dataset's realized rate scatters around the true one.
        if self.has_missing_pattern:
            # The fitted pattern's own overall rate, with the spread of the per-dataset shift.
            fitted = pattern_rate(self.missing_individuals, self.missing_loci)
            return abs(rate - fitted) <= 0.25 * fitted + 0.01
        if self.missing_range is not None:
            low, high = self.missing_range
            return low - 0.01 <= rate <= high + 0.01
        return abs(rate - self.missing_rate) <= 0.25 * self.missing_rate + 0.01


@dataclass
class Pedigree:
    """Parentage of every simulated individual.

    Attributes:
        breeders: Number of breeders N of the founders' generation (individuals 0..N-1 of each
            generation breed: the first N/2 are female, the rest male).
        sizes: Number of individuals in each generation 0..T (>= breeders).
        parents: parents[t - 1] is a (sizes[t], 2) array of (mother, father) indices, among the
            breeders of generation t - 1, of the individuals of generation t (t = 1..T).
        sample_generations: Generation each sample is drawn from (increasing).
        sample_members: For each sample, the indices of the sampled individuals.
        immigrants: immigrants[t - 1] flags the immigrants of generation t (whose parents
            rows are -1); empty for a closed population.
        breeders_by_generation: Breeders of each generation 0..T-1 when the size changes;
            empty = `breeders` in every generation.
        extra: Plan II: the number of sampled-only individuals appended to each generation
            0..T (the last sizes[t] - extra[t] .. sizes[t] - 1), left out of the offspring
            counts of the realized Ne; empty = none (Plan I).
    """

    breeders: int
    sizes: list[int]
    parents: list[np.ndarray]
    sample_generations: list[int]
    sample_members: list[np.ndarray]
    immigrants: list[np.ndarray] = field(default_factory=list)
    breeders_by_generation: list[int] = field(default_factory=list)
    extra: list[int] = field(default_factory=list)

    def breeders_at(self, generation: int) -> int:
        """Number of breeders of one generation.

        Args:
            generation: Generation index 0..T-1.

        Returns:
            Its breeders (individuals 0..N-1 of that generation).
        """
        if self.breeders_by_generation:
            return self.breeders_by_generation[generation]
        return self.breeders


@dataclass
class SimulatedDataset:
    """One simulated dataset.

    Attributes:
        samples: Genotype matrices, (S_i, C) int8, 0/1/2 and -1 = missing: C = L SNPs, or for
            microsatellites C = sum(k_j - 1) allele-indicator columns (`design.n_columns`).
        ne: Target: realized Ne (see module docstring); the network learns log10 of this.
        nominal_ne: Nominal population size N drawn from the prior (Ne = N in expectation).
        transition_ne: Realized Ne of every generation transition 1..T.
        loci_simulated: Loci simulated before filtering, to reach L passing loci.
        alleles: Microsatellites only: the raw genotypes, (S_i, L, 2) int16 repeat numbers with
            -1 = missing (for estimators that take alleles, e.g. NeEstimator); None for SNPs.
        chromosomes: Haploid chromosome number of a linked dataset (drawn per dataset under
            `SimulatorConfig.chromosome_range`); 0 for unlinked loci.
        locus_chromosome: With a known map: (L,) int16 chromosome index of each kept locus
            (column order); None otherwise.
        locus_position: With a known map: (L,) float32 position in Morgans of each kept locus,
            -1 when the map has no positions; None otherwise.
    """

    samples: list[np.ndarray]
    ne: float
    nominal_ne: int
    transition_ne: np.ndarray
    loci_simulated: int
    alleles: list[np.ndarray] | None = None
    chromosomes: int = 0
    locus_chromosome: np.ndarray | None = None
    locus_position: np.ndarray | None = None


@dataclass
class SimulationBatch:
    """A batch of datasets for one design, with everything needed to reproduce it.

    Attributes:
        design: The sampling design.
        datasets: The datasets.
        config: Simulator settings.
        prior: Prior the nominal Ne was drawn from.
        seed: Root seed of the batch.
        timing: Wall/CPU time of the whole batch.
    """

    design: SamplingDesign
    datasets: list[SimulatedDataset]
    config: SimulatorConfig
    prior: LogUniformPrior
    seed: int
    timing: TimingRecord = field(default_factory=lambda: TimingRecord("simulate_batch"))


def draw_pedigree(
    nominal_ne: int,
    design: SamplingDesign,
    first_generation: int,
    rng: np.random.Generator,
    migration: float = 0.0,
    pulse: float = 0.0,
    breeders_by_generation: list[int] | None = None,
    sampling_plan: str = "I",
) -> Pedigree:
    """Draw the parentage of all generations and which individuals are sampled.

    Args:
        nominal_ne: Population size N (even: N/2 females, N/2 males); ignored when
            `breeders_by_generation` is given.
        design: Sampling design (sample sizes and gaps).
        first_generation: Generation of the first sample.
        rng: Random generator.
        migration: Probability that an individual of generations 1..T is an immigrant.
        pulse: Extra immigrant probability in generation first_generation - 1.
        breeders_by_generation: Size-change scenario: the size of every generation 0..T (T =
            the last sample's generation; generation T does not breed), each even and >= 2.
        sampling_plan: "I": samples are drawn from each generation's individuals (the
            breeders, plus non-breeders when S_i > N); "II": each sample is S_i extra
            individuals appended to its generation, offspring of the previous generation's
            breeders who never breed themselves (founders, at generation 0).

    Returns:
        The pedigree.

    Raises:
        ValueError: If a size is odd or below 2, or `breeders_by_generation` does not cover
            generations 0..T.
    """
    sample_generations = [first_generation + sum(design.gaps[:i]) for i in range(design.n_samples)]
    sample_size_at = dict(zip(sample_generations, design.sample_sizes, strict=True))
    n_generations = sample_generations[-1]
    breeding = list(breeders_by_generation or [nominal_ne] * (n_generations + 1))
    if len(breeding) != n_generations + 1:
        raise ValueError(
            f"breeders_by_generation needs {n_generations + 1} sizes, got {len(breeding)}"
        )
    for size in breeding:
        if size < 2 or size % 2:
            raise ValueError(f"two-sex population size must be even and >= 2, got {size}")
    if sampling_plan == "II":
        extra = [sample_size_at.get(t, 0) for t in range(n_generations + 1)]
        sizes = [b + e for b, e in zip(breeding, extra, strict=True)]
    else:
        extra = []
        sizes = [breeding[0]] + [
            max(breeding[t], sample_size_at.get(t, 0)) for t in range(1, n_generations + 1)
        ]
    # Mothers are breeders 0..N/2-1 and fathers N/2..N-1 of the parents' generation, never the
    # extra sampled-only individuals.
    parents = [
        np.stack(
            [
                rng.integers(0, breeding[t - 1] // 2, sizes[t]),
                rng.integers(breeding[t - 1] // 2, breeding[t - 1], sizes[t]),
            ],
            1,
        )
        for t in range(1, len(sizes))
    ]
    if sampling_plan == "II":
        # The appended individuals, in full: they exist only to be sampled.
        members = [np.arange(breeding[g], sizes[g]) for g in sample_generations]
    else:
        members = [
            np.sort(rng.choice(sizes[g], size=s, replace=False))
            for g, s in zip(sample_generations, design.sample_sizes, strict=True)
        ]
    immigrants = []
    if migration or pulse:
        for t in range(1, len(sizes)):
            # Independent chances: an individual is local only if neither process replaced it.
            local = (1 - migration) * ((1 - pulse) if t == first_generation - 1 else 1)
            flags = rng.random(sizes[t]) >= local
            parents[t - 1][flags] = -1
            immigrants.append(flags)
    # A constant size keeps the scalar form (and so the founders' N and that of `realized_ne`).
    by_generation = breeding[:-1] if breeders_by_generation else []
    return Pedigree(
        breeding[0], sizes, parents, sample_generations, members, immigrants, by_generation, extra
    )


def breeding_sizes(nominal_ne: int, config: SimulatorConfig, last_generation: int) -> list[int]:
    """Size of every generation under the size-change scenario (see module docstring).

    Args:
        nominal_ne: Drawn size N of the last sample's parents (generation T - 1).
        config: Simulator settings with `growth` or `crash` set.
        last_generation: Generation T of the last sample.

    Returns:
        Sizes of generations 0..T, each rounded to an even number >= 2.
    """
    parents = last_generation - 1
    change = parents - config.since  # the first generation at the new size or rate
    sizes = []
    for g in range(last_generation + 1):
        if config.growth:
            # Constant up to the generation before the change, then (1 + growth) per
            # generation, anchored at N on the parents.
            size = nominal_ne * (1 + config.growth) ** (max(g, change - 1) - parents)
        else:
            size = nominal_ne if g >= change else nominal_ne / config.crash
        sizes.append(2 * max(1, round(size / 2)))
    return sizes


def realized_ne(n_parents: int, parents: np.ndarray) -> float:
    """Demographic Ne of one transition, for separate sexes (Waples 2006; Crow & Denniston 1988).

    Args:
        n_parents: Number of breeders in the parental generation (N, both sexes).
        parents: (n_offspring, 2) (mother, father) indices of the offspring generation; rows
            of -1 (immigrants) are left out, so this is the local Ne.

    Returns:
        (k N - 2) / (k - 1 + Vk / k) + 0.5 (Waples 2006, eq. 11), with k and Vk
        the mean and variance (divisor N) of the number of offspring of each breeder. Under
        random mating with N/2 of each sex at constant size, k = 2 and E[Vk] = 2 - 4/N, which
        gives N + 0.5.
    """
    k = np.bincount(parents[parents[:, 0] >= 0].ravel(), minlength=n_parents)
    k_mean = k.mean()
    return float((k_mean * n_parents - 2) / (k_mean - 1 + k.var() / k_mean) + 0.5)


def transition_ne(pedigree: Pedigree) -> np.ndarray:
    """Realized Ne of every transition in the pedigree.

    Args:
        pedigree: The pedigree.

    Returns:
        Array of length T; entry t - 1 is the realized Ne of generation t - 1 producing t.
    """
    extra = pedigree.extra or [0] * len(pedigree.sizes)
    # Plan II's sampled-only offspring (the last rows) are not offspring that join the
    # population, so they stay out of the breeders' offspring counts.
    return np.array(
        [
            realized_ne(pedigree.breeders_at(t), p[: len(p) - extra[t + 1]])
            for t, p in enumerate(pedigree.parents)
        ],
        dtype=float,
    )


def target_ne(pedigree: Pedigree, per_transition: np.ndarray) -> float:
    """Target Ne of a dataset (see module docstring).

    Args:
        pedigree: The pedigree.
        per_transition: Output of `transition_ne`.

    Returns:
        Realized Ne of the parents of the (single) sampled generation, or the harmonic mean
        of realized Ne over the transitions between the first and last samples. Under Plan II
        those are the transitions between the parents of the first and of the last sample, if these
        are equally many, and the same as under Plan I if not. A single Plan II sample is not among
        the offspring counted for its parents: its truth has the right level, but given the parents
        it varies independently of the sample.
    """
    first, last = pedigree.sample_generations[0], pedigree.sample_generations[-1]
    if first == last:
        return float(per_transition[first - 1])
    if pedigree.extra and pedigree.breeders_at(first - 1) == pedigree.breeders_at(last - 1):
        # A Plan II sample shows its parents' allele frequencies, so the drift between samples is
        # that from generation first - 1 to last - 1 (Waples 1989). A transition's drift goes by
        # its number of offspring (Waples 2005), but its realized Ne by its number of parents. Over
        # the whole period the two agree only if it starts and ends at the same size; otherwise the
        # later transitions have the right level, though the samples did not see the last of them.
        first, last = first - 1, last - 1
    # Transitions producing generations first + 1 .. last.
    return harmonic_mean(per_transition[first:last])


def pack(haplotypes: np.ndarray) -> np.ndarray:
    """Bit-pack haplotypes along loci, 64 loci per uint64 word.

    Args:
        haplotypes: (n, L) array of 0/1 (any integer or bool dtype).

    Returns:
        (n, ceil(L / 64)) uint64 array; unused trailing bits are zero.
    """
    packed = np.packbits(haplotypes.astype(bool), axis=1, bitorder="little")
    pad = (-packed.shape[1]) % 8
    if pad:
        packed = np.pad(packed, ((0, 0), (0, pad)))
    return np.ascontiguousarray(packed).view(np.uint64)


def unpack(packed: np.ndarray, n_loci: int) -> np.ndarray:
    """Inverse of `pack`.

    Args:
        packed: (n, W) uint64 array from `pack`.
        n_loci: Number of loci L to keep.

    Returns:
        (n, L) uint8 array of 0/1.
    """
    bits = np.unpackbits(np.ascontiguousarray(packed).view(np.uint8), axis=1, bitorder="little")
    return bits[:, :n_loci]


def transmit(
    packed: np.ndarray,
    parents: np.ndarray,
    rng: np.random.Generator,
    linkage: LinkageMap | None = None,
) -> np.ndarray:
    """Produce offspring haplotypes from bit-packed parental haplotypes.

    Args:
        packed: (2N, W) uint64 packed parental haplotypes; rows 2i and 2i + 1 are parent i's.
        parents: (n, 2) parent indices of the n offspring.
        rng: Random generator.
        linkage: Map of the loci for crossing over; None for unlinked loci.

    Returns:
        (2n, W) uint64 packed offspring haplotypes; rows 2j, 2j + 1 are offspring j's gametes.
    """
    n, words = parents.shape[0], packed.shape[1]
    child = np.empty((2 * n, words), dtype=np.uint64)
    for j in (0, 1):
        if linkage is None:
            # Free recombination: one fair random bit per locus picks the parental haplotype.
            take_second = np.frombuffer(rng.bytes(8 * n * words), dtype=np.uint64)
            take_second = take_second.reshape(n, words)
        else:
            take_second = pack(gamete_choice(linkage, n, rng))
        first = packed[2 * parents[:, j]]
        second = packed[2 * parents[:, j] + 1]
        child[j::2] = (first & ~take_second) | (second & take_second)
    return child


def _genotypes(packed: np.ndarray, members: np.ndarray, n_loci: int) -> np.ndarray:
    """0/1/2 genotypes of selected individuals.

    Args:
        packed: (2n, W) packed haplotypes of a generation.
        members: Indices of the individuals to return.
        n_loci: Number of loci L.

    Returns:
        (len(members), L) int8 genotypes.
    """
    first = unpack(packed[2 * members], n_loci)
    second = unpack(packed[2 * members + 1], n_loci)
    return (first + second).astype(np.int8)


def neutral_frequencies(
    n_copies: int, n_loci: int, rng: np.random.Generator, power: float = 1.0
) -> np.ndarray:
    """Allele frequencies from the standard neutral site-frequency spectrum (Fu 1995, eq. 1).

    Fu credits this expectation to Ewens (1979).

    Args:
        n_copies: Gene copies in the founder population (2N).
        n_loci: Number of loci.
        rng: Random generator.
        power: Exponent of the spectrum, P(i) proportional to 1/i**power (1 = neutral; other
            values for misspecification tests).

    Returns:
        (n_loci,) frequencies i / n_copies with P(i) proportional to 1/i**power,
        i = 1..n_copies - 1.
    """
    i = np.arange(1, n_copies)
    weights = 1.0 / i if power == 1 else i ** -float(power)
    return rng.choice(i, size=n_loci, p=weights / weights.sum()) / n_copies


def simulate_loci(
    pedigree: Pedigree, n_loci: int, config: SimulatorConfig, rng: np.random.Generator
) -> tuple[list[np.ndarray], LinkageMap | None]:
    """Pass a chunk of fresh loci down a pedigree and return the samples' genotypes.

    Args:
        pedigree: Parentage drawn by `draw_pedigree`.
        n_loci: Loci in this chunk (before filtering). With a known map, at least this many:
            each data locus gets ceil(n_loci / L_map) candidates.
        config: Simulator settings (missingness; linkage map when `chromosomes` > 0, placed
            afresh for this chunk, with loci in map order).
        rng: Random generator.

    Returns:
        One (S_i, loci) int8 genotype matrix per sample, with missingness applied, and the
        loci's map (None for unlinked loci).
    """
    linkage = None
    if config.founders == "coalescent":
        if config.has_map:
            linkage = place_on_map(
                np.array(config.map_chromosome),
                np.array(config.map_position) if config.map_position else None,
                np.array(config.map_lengths),
                math.ceil(n_loci / len(config.map_chromosome)),
                rng,
            )
        else:
            linkage = place_loci(n_loci, config.chromosomes, config.chromosome_morgans, rng)
        # Only the sampled genomes, traced back through the pedigree by msprime.
        samples = sample_genotypes(pedigree, linkage, rng)
        return _with_missing(samples, config, rng), linkage
    else:
        if config.chromosomes:
            linkage = place_loci(n_loci, config.chromosomes, config.chromosome_morgans, rng)
        # The spectrum's population size; at least 2 copies, so that a locus can segregate.
        copies = max(2, round(2 * pedigree.breeders * config.founder_scale))
        freq = neutral_frequencies(copies, n_loci, rng, config.founder_power)
        if config.migrates:
            pool = freq  # the migrant pool; the deme's founders are F_ST = fst diverged from it
            fst = config.migrant_fst or 1 / (1 + 4 * pedigree.breeders * config.migration)
            freq = rng.beta(pool * (1 - fst) / fst, (1 - pool) * (1 - fst) / fst)
        packed = pack(rng.random((2 * pedigree.breeders, n_loci)) < freq)
    members_at = dict(zip(pedigree.sample_generations, pedigree.sample_members, strict=True))
    samples: list[np.ndarray] = []
    for t, parents in enumerate(pedigree.parents, start=1):
        # Immigrants exist only when config.migrates, so `pool` is always set here.
        if pedigree.immigrants:
            arrivals = np.flatnonzero(pedigree.immigrants[t - 1])
            packed = transmit(packed, np.where(parents < 0, 0, parents), rng, linkage)
            if len(arrivals):
                # Immigrants replace whatever was transmitted to their rows.
                fresh = pack(rng.random((2 * len(arrivals), n_loci)) < pool)
                packed[2 * arrivals] = fresh[0::2]
                packed[2 * arrivals + 1] = fresh[1::2]
        else:
            packed = transmit(packed, parents, rng, linkage)
        if t in members_at:
            samples.append(_genotypes(packed, members_at[t], n_loci))
    return _with_missing(samples, config, rng), linkage


def _with_missing(
    samples: list[np.ndarray], config: SimulatorConfig, rng: np.random.Generator
) -> list[np.ndarray]:
    """Apply the configured missingness: a fitted pattern, or uniform at `missing_rate`.

    Args:
        samples: Complete genotype matrices, one per sample.
        config: Simulator settings (a pattern's individual effects already drawn per dataset
            by `simulate_dataset`).
        rng: Random generator.

    Returns:
        The samples with missing genotypes set to -1.
    """
    if config.has_missing_pattern:
        return apply_missingness(samples, config.missing_individuals, config.missing_loci, rng)
    return [add_missing(s, config.missing_rate, rng) for s in samples]


def simulate_dataset(
    design: SamplingDesign,
    nominal_ne: float,
    rng: np.random.Generator,
    config: SimulatorConfig | None = None,
) -> SimulatedDataset:
    """Simulate one dataset with exactly `design.n_loci` loci passing the filters.

    Args:
        design: Sampling design.
        nominal_ne: Nominal size; the population size N is nominal_ne rounded to the nearest
            even number (N/2 of each sex).
        rng: Random generator.
        config: Simulator settings; defaults to `SimulatorConfig()`.

    Returns:
        The dataset, whose target `ne` is the realized Ne (see module docstring).

    Raises:
        ValueError: If nominal_ne < 2, a known map's loci differ from the design's L, or the
            genotype artifact is set for a microsatellite design.
        SimulationError: If too few loci pass the filters within the loci budget.
    """
    config = config or SimulatorConfig()
    if config.min_sample_size:
        # Drawn first, so the rest of the dataset is simulated as for a fixed design of
        # these sizes.
        sizes = tuple(int(rng.integers(min(config.min_sample_size, s), s + 1))
                      for s in design.sample_sizes)  # fmt: skip
        design = replace(design, sample_sizes=sizes)
        config = replace(config, min_sample_size=0)
    if config.has_missing_pattern:
        # The same individuals for every chunk of loci: draw their effects once per dataset.
        config = replace(
            config, missing_individuals=draw_individuals(config.missing_individuals, rng)
        )
    if config.missing_range is not None:
        # One rate per dataset, so every locus and sample of a dataset shares it as in data.
        config = replace(
            config, missing_rate=float(rng.uniform(*config.missing_range)), missing_range=None
        )
    if config.chromosome_range is not None:
        # One genome per dataset, log-uniform over the integers low..high (Chr spans orders
        # of magnitude across species; LD bias goes roughly with ln Chr).
        low, high = config.chromosome_range
        draw = int(np.exp(rng.uniform(np.log(low), np.log(high + 1))))
        config = replace(config, chromosomes=min(draw, high), chromosome_range=None)
    if design.is_microsat:
        if config.het_artifact:
            raise ValueError("the genotype artifact applies to SNP designs only")
        from neuralne.simulate.microsat import simulate_microsat_dataset  # imports this module

        return simulate_microsat_dataset(design, nominal_ne, rng, config)
    if config.life_table:
        # Imported here: age_structure imports this module (see SimulatorConfig).
        from neuralne.simulate.age_structure import life_table_by_name, simulate_age_dataset

        table = life_table_by_name(config.life_table)
        return simulate_age_dataset(design, table, nominal_ne, config.sampling, rng, config)
    if nominal_ne < 2:
        raise ValueError(f"nominal_ne must be >= 2, got {nominal_ne}")
    if config.has_map and len(config.map_chromosome) != design.n_loci:
        raise ValueError(
            f"the known map has {len(config.map_chromosome)} loci but the design {design.n_loci}"
        )
    n = 2 * max(1, round(nominal_ne / 2))
    first_generation = int(rng.integers(config.duration[0], config.duration[1] + 1))
    breeding = None
    if config.changes_size:
        # The drawn duration is the constant-size stretch before the change; push the first
        # sample later if the change (since + 1 generations before the last sample) would
        # otherwise come earlier.
        span = sum(design.gaps)
        first_generation = max(first_generation, first_generation + 1 + config.since - span)
        breeding = breeding_sizes(n, config, first_generation + span)
    pedigree = draw_pedigree(
        n,
        design,
        first_generation,
        rng,
        config.migration,
        config.pulse,
        breeding,
        config.sampling_plan,
    )
    per_transition = transition_ne(pedigree)

    # On a map a chromosome with few loci can need many times more candidates than the rest.
    budget = config.max_loci_factor * design.n_loci * (MAP_BUDGET if config.has_map else 1)
    kept: list[list[np.ndarray]] = [[] for _ in range(design.n_samples)]
    n_kept = n_simulated = 0
    # Linked chunks cannot be topped up (each retry is a new genome and, with coalescent
    # founders, a new msprime run), so start from a pessimistic pass rate.
    pass_rate = LINKED_FIRST_PASS_RATE if config.chromosomes else 1.0
    if config.has_map:
        map_counts = np.bincount(config.map_chromosome, minlength=config.chromosomes)
        map_rates = np.full(len(map_counts), LINKED_FIRST_PASS_RATE)
        per_locus = 0
    while n_kept < design.n_loci:
        if n_simulated >= budget:
            raise SimulationError(
                f"only {n_kept} of {design.n_loci} loci passed after simulating {n_simulated} "
                f"(N={n}, design {design.key()})"
            )
        # Size the next chunk from the pass rate so far, with 20% headroom.
        needed = design.n_loci - n_kept
        chunk = min(budget - n_simulated, math.ceil(1.2 * needed / max(pass_rate, 0.02)))
        if config.has_map:
            # Every chromosome must reach its own count, so size from the worst one; each
            # data locus spawns the same number of candidates, so the chunk is a multiple of L.
            # At most twice as many each time: one chromosome can fall short by bad luck.
            wanted = _candidates_per_locus(map_counts, map_rates)
            per_locus = min(wanted, 2 * per_locus) if per_locus else wanted
            chunk = min(per_locus, (budget - n_simulated) // design.n_loci) * design.n_loci
        if config.chromosomes and chunk < design.n_loci:
            # A linked chunk this small can never hold L passing loci: fail now rather than
            # spend one more (possibly msprime) simulation on it.
            raise SimulationError(
                f"linked loci: the remaining budget of {chunk} loci cannot give "
                f"{design.n_loci} passing loci (N={n}, design {design.key()})"
            )
        chunk_samples, linkage = simulate_loci(pedigree, chunk, config, rng)
        mask = passing_loci(chunk_samples, config.maf, config.min_call_rate)
        n_simulated += chunk_samples[0].shape[1]
        if config.has_map:
            # Keep the data's number of loci on every chromosome.
            chosen, map_rates = _chosen_on_map(mask, linkage, map_counts, rng)
            if chosen is None:
                continue
            kept = [[s[:, chosen]] for s in chunk_samples]
            n_kept = design.n_loci
            break
        if config.chromosomes:
            # Linked loci must share one map and one set of meioses, so chunks cannot be
            # topped up: retry with a bigger genome until one chunk alone has enough loci.
            passing = np.flatnonzero(mask)
            pass_rate = max(len(passing) / chunk, 1e-9)
            if len(passing) < design.n_loci:
                continue
            # A random subset in random order, so any prefix (e.g. the spare loci of a
            # temporal cell, or one sample's polymorphic loci) spans the whole genome.
            chosen = rng.permutation(passing)[: design.n_loci]
            kept = [[s[:, chosen]] for s in chunk_samples]
            n_kept = design.n_loci
            break
        for i, s in enumerate(chunk_samples):
            kept[i].append(s[:, mask])
        n_kept += int(mask.sum())
        pass_rate = max(n_kept / n_simulated, 1e-9)

    samples = [np.concatenate(parts, axis=1)[:, : design.n_loci] for parts in kept]
    if config.het_artifact:
        # From a generator of its own, drawn last, so the clean data are those of the same
        # dataset without the artifact (paired comparison with the ideal cell).
        artifact_rng = np.random.default_rng(rng.integers(2**63))
        samples[-1] = add_het_artifact(
            samples[-1], config.het_artifact_loci, config.het_artifact_rate, artifact_rng
        )
    logger.debug("Simulated N=%d: %d loci for %d passing", n, n_simulated, design.n_loci)
    if n_simulated > LOW_PASS_RATE_FACTOR * design.n_loci:
        logger.warning(
            "Simulated %d loci to keep %d (N=%d, design %s): few loci pass the filters",
            n_simulated,
            design.n_loci,
            n,
            design.key(),
        )
    locus_chromosome = locus_position = None
    if config.has_map:
        locus_chromosome = linkage.chromosome[chosen].astype(np.int16)
        locus_position = (
            linkage.position[chosen].astype(np.float32)
            if config.map_position
            else np.full(design.n_loci, -1, np.float32)
        )
    return SimulatedDataset(
        samples,
        target_ne(pedigree, per_transition),
        n,
        per_transition,
        n_simulated,
        chromosomes=config.chromosomes,
        locus_chromosome=locus_chromosome,
        locus_position=locus_position,
    )


def _candidates_per_locus(counts: np.ndarray, rates: np.ndarray) -> int:
    """Candidates per data locus so that every chromosome likely reaches its count.

    A chromosome with n_c data loci and pass rate r_c expects k n_c r_c passing candidates out
    of k n_c, with a standard deviation of about sqrt(n_c); a margin of 1 + 3 / sqrt(n_c) (at
    least 1.2) keeps the chance of a retry (a new msprime run) small even for chromosomes with
    few loci. Extra candidates are cheap: msprime's work grows with the genetic length, not
    the number of sites.

    Args:
        counts: (C,) data loci per chromosome.
        rates: (C,) estimated pass rate per chromosome.

    Returns:
        Candidates per data locus (>= 1).
    """
    margin = np.maximum(1.2, 1 + 3 / np.sqrt(np.maximum(counts, 1)))
    return max(1, math.ceil(float(np.max(margin / np.maximum(rates, 0.02)))))


def _chosen_on_map(
    mask: np.ndarray, linkage: LinkageMap, counts: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray | None, np.ndarray]:
    """Passing candidates to keep: the data's number on each chromosome.

    With positions, the closest to each data locus (`_closest_passing`); without, at random.

    Args:
        mask: (candidates,) loci passing the filters.
        linkage: The candidates' map.
        counts: (C,) data loci per chromosome.
        rng: Random generator.

    Returns:
        Indices of the kept candidates in random order (so any prefix spans the genome, as
        for other linked datasets), or None if some chromosome has too few passing; and each
        chromosome's pass rate in this chunk, to size a retry.
    """
    candidates = np.bincount(linkage.chromosome, minlength=len(counts))
    passing_counts = np.bincount(linkage.chromosome[mask], minlength=len(counts))
    rates = np.maximum(passing_counts / np.maximum(candidates, 1), 1e-9)
    if (passing_counts < counts).any():
        return None, rates
    if linkage.near is not None:
        return rng.permutation(_closest_passing(mask, linkage, rng)), rates
    chosen = [
        rng.choice(np.flatnonzero(mask & (linkage.chromosome == c)), n_c, replace=False)
        for c, n_c in enumerate(counts)
    ]
    return rng.permutation(np.concatenate(chosen)), rates


def _closest_passing(mask: np.ndarray, linkage: LinkageMap, rng: np.random.Generator) -> np.ndarray:
    """The passing candidate closest to each data locus, none used twice.

    As Quinto-Cortés et al. (2018) match simulated sites to those of a SNP array: the frequency
    filter first, then the closest of the sites that pass. A program based on theirs
    (github.com/agladstein/SimPrily) uses no site twice either. Ours differs from theirs in that:

    - the filter is the one on the samples' own frequencies, not a cut-off in a discovery panel;
    - distances are genetic, not physical;
    - candidates lie only around the data loci (`place_on_map`), not all along a region, so a locus
      with none that passes takes one of a neighbour's;
    - when too few pass, more candidates are drawn for the same pedigree, not a new simulation;
    - loci with a passing candidate of their own go first, and the rest follow at random (the
      paper gives no order; the program goes along the chromosome).

    Args:
        mask: (candidates,) loci passing the filters, enough of them on every chromosome.
        linkage: The candidates' map, with the data loci they were placed around.
        rng: Random generator.

    Returns:
        (data loci,) indices of candidates, all different.
    """
    n_loci = len(linkage.near)
    own = mask.reshape(n_loci, -1)
    per_locus = own.shape[1]
    distance = np.abs(linkage.position.reshape(n_loci, -1) - linkage.near[:, None])
    chosen = np.argmin(np.where(own, distance, np.inf), axis=1) + np.arange(n_loci) * per_locus
    without = np.flatnonzero(~own.any(axis=1))
    free = mask.copy()
    free[np.delete(chosen, without)] = False
    for locus in rng.permutation(without):
        left = np.flatnonzero(free & (linkage.chromosome == linkage.chromosome[locus * per_locus]))
        chosen[locus] = left[np.argmin(np.abs(linkage.position[left] - linkage.near[locus]))]
        free[chosen[locus]] = False
    return chosen


def warn_skipped(skipped: int, n: int) -> None:
    """Warn that some datasets could not be simulated.

    Args:
        skipped: How many.
        n: Of how many.
    """
    if skipped:
        logger.warning("Could not simulate %d of %d datasets: too few loci pass the filters",
                       skipped, n)  # fmt: skip


def simulate_batch(
    design: SamplingDesign,
    n_datasets: int,
    seed: int,
    prior: LogUniformPrior | None = None,
    config: SimulatorConfig | None = None,
) -> SimulationBatch:
    """Simulate a reproducible batch of datasets with nominal Ne drawn from the prior.

    Each dataset gets its own child seed (numpy SeedSequence), so dataset i is the same however
    the batch is later split across workers.

    Args:
        design: Sampling design.
        n_datasets: Number of datasets.
        seed: Root seed.
        prior: Prior on the nominal Ne; defaults to `LogUniformPrior()`.
        config: Simulator settings; defaults to `SimulatorConfig()`.

    Returns:
        The batch, including its timing.
    """
    prior = prior or LogUniformPrior()
    config = config or SimulatorConfig()
    logger.info("Simulating %d datasets for design %s (seed %d)", n_datasets, design.key(), seed)
    with timed("simulate_batch", design=design.key(), n=n_datasets) as timing:
        datasets = [simulate_indexed(design, seed, i, prior, config) for i in range(n_datasets)]
    return SimulationBatch(design, datasets, config, prior, seed, timing)


def simulate_indexed(
    design: SamplingDesign,
    seed: int,
    index: int,
    prior: LogUniformPrior | None = None,
    config: SimulatorConfig | None = None,
) -> SimulatedDataset:
    """Simulate dataset number `index` of the stream with root seed `seed`.

    Dataset i is seeded from SeedSequence(seed, spawn_key=(i,)), the same child that
    `SeedSequence(seed).spawn(n)[i]` gives. So dataset i is identical whether it comes from
    `simulate_batch` or from an endless training stream, however the work is split up.

    Args:
        design: Sampling design.
        seed: Root seed.
        index: Position of the dataset in the stream (>= 0).
        prior: Prior on the nominal Ne; defaults to `LogUniformPrior()`.
        config: Simulator settings; defaults to `SimulatorConfig()`.

    Returns:
        The dataset.

    Raises:
        SimulationError: If too few loci pass the filters within the loci budget.
    """
    prior = prior or LogUniformPrior()
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index,)))
    return simulate_dataset(design, prior.sample(rng), rng, config)
