"""Physical linkage for the forward simulator: a genetic map and crossovers per meiosis.

Loci are placed uniformly at random on `n_chromosomes` chromosomes of equal genetic length (in
Morgans), as in Waples, Larson & Waples (2016, Heredity 117:233), who placed loci randomly on
chromosomes of 100 cM, or, when the data's own map is known, on that map (`place_on_map`).
Each meiosis draws a Poisson number of crossovers per chromosome with mean equal to its
length, at uniform positions (Haldane 1919: no interference), and starts each
chromosome on a random parental haplotype, so loci on different chromosomes still assort
independently.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # wright_fisher imports this module
    from neuralne.simulate.wright_fisher import Pedigree


@dataclass(frozen=True)
class LinkageMap:
    """Genetic positions of a set of loci.

    Attributes:
        chromosome: (L,) chromosome index of each locus, sorted ascending.
        position: (L,) position in Morgans from the chromosome's start, ascending within each
            chromosome.
        lengths: (C,) genetic length of each chromosome in Morgans.
        near: For candidates placed around a dataset's own loci: the positions of those, in the
            same order, on the same scale. Else None.
    """

    chromosome: np.ndarray
    position: np.ndarray
    lengths: np.ndarray
    near: np.ndarray | None = None

    @property
    def n_loci(self) -> int:
        """Number of loci on the map."""
        return len(self.chromosome)

    @property
    def n_chromosomes(self) -> int:
        """Number of chromosomes."""
        return len(self.lengths)


def place_loci(
    n_loci: int, n_chromosomes: int, length: float, rng: np.random.Generator
) -> LinkageMap:
    """Place loci uniformly at random over a genome of equal-length chromosomes.

    Args:
        n_loci: Number of loci.
        n_chromosomes: Number of chromosomes (>= 1).
        length: Genetic length of each chromosome in Morgans (> 0).
        rng: Random generator.

    Returns:
        The map, with loci ordered by chromosome and position.

    Raises:
        ValueError: If n_chromosomes < 1 or length <= 0.
    """
    if n_chromosomes < 1 or length <= 0:
        raise ValueError(f"need n_chromosomes >= 1 and length > 0, got {n_chromosomes}, {length}")
    chromosome = rng.integers(0, n_chromosomes, n_loci)
    position = rng.random(n_loci) * length
    order = np.lexsort((position, chromosome))
    return LinkageMap(chromosome[order], position[order], np.full(n_chromosomes, float(length)))


def genome_fields(
    chromosome: np.ndarray, position_cm: np.ndarray | None, morgans: float = 1.0
) -> dict[str, tuple]:
    """`SimulatorConfig` map fields for a dataset's map.

    Chromosome labels become indices 0..C-1 in sorted label order, and loci are sorted by
    chromosome and position, so the fields (and the keys hashed from them) do not depend on
    the order of the data's loci.

    Args:
        chromosome: (L,) chromosome label of each locus (any hashable labels, e.g. str).
        position_cm: (L,) positions in cM, or None when only each locus's chromosome is known.
        morgans: Without positions only: genetic length of every chromosome in Morgans.

    Returns:
        `map_chromosome`, `map_position` (Morgans; empty without positions) and `map_lengths`
        (Morgans: each chromosome's last mapped position, or `morgans` without positions).
    """
    labels, index = np.unique(np.asarray(chromosome), return_inverse=True)
    if position_cm is None:
        index = np.sort(index)
        return {
            "map_chromosome": tuple(int(c) for c in index),
            "map_position": (),
            "map_lengths": (float(morgans),) * len(labels),
        }
    # Rounded to 0.0001 cM, finer than any linkage map resolves, so the JSON stays short.
    position = np.round(np.asarray(position_cm, dtype=float) / 100, 6)
    order = np.lexsort((position, index))
    lengths = np.zeros(len(labels))
    np.maximum.at(lengths, index, position)
    return {
        "map_chromosome": tuple(int(c) for c in index[order]),
        "map_position": tuple(float(x) for x in position[order]),
        "map_lengths": tuple(float(x) for x in lengths),
    }


# How far candidates spread around a data locus, as a share of the way to the midpoint with its
# nearer neighbour. Not 0, as candidates at one place share a genealogy, so all can fail together.
CELL_SHARE = 0.5
ALONE_SPREAD = 0.5  # Morgans each side of a chromosome's only locus, whose place does not matter


def place_on_map(
    chromosome: np.ndarray,
    position: np.ndarray | None,
    lengths: np.ndarray,
    per_locus: int,
    rng: np.random.Generator,
) -> LinkageMap:
    """Candidate loci placed on the data's map, `per_locus` for each data locus (stratified).

    With positions, each candidate falls uniformly in its data locus's cell, which reaches
    `CELL_SHARE` of the way to the midpoint with its nearer neighbour on the chromosome, equally on
    both sides, so that loci close together stay so (tied loci have cells of no width). Cells do
    not overlap, so candidates i * per_locus to (i + 1) * per_locus - 1 are data locus i's. Where a
    chromosome's positions start does not matter: they are moved up if a cell would pass 0.
    Without positions, candidates fall uniformly on their locus's chromosome.

    Args:
        chromosome: (L,) data loci's chromosome indices, sorted (as in `genome_fields`).
        position: (L,) data loci's positions in Morgans, ascending within each chromosome, or
            None when only each locus's chromosome is known.
        lengths: (C,) chromosome lengths in Morgans.
        per_locus: Candidates per data locus (>= 1).
        rng: Random generator.

    Returns:
        The candidates' map, ordered by chromosome and position.
    """
    candidate_chromosome = np.repeat(chromosome, per_locus)
    near = None
    if position is None:
        candidate_position = rng.random(len(candidate_chromosome)) * lengths[candidate_chromosome]
    else:
        # A locus's cell ends halfway to its neighbours on the same chromosome.
        same_next = np.append(chromosome[1:] == chromosome[:-1], False)
        same_prev = np.insert(chromosome[1:] == chromosome[:-1], 0, False)
        midpoint = (position[1:] + position[:-1]) / 2
        below = np.where(same_prev, position - np.insert(midpoint, 0, 0.0), np.inf)
        above = np.where(same_next, np.append(midpoint, 0.0) - position, np.inf)
        nearer = np.minimum(below, above)
        reach = np.where(np.isinf(nearer), ALONE_SPREAD, CELL_SHARE * nearer)
        shift, end = np.zeros(len(lengths)), np.array(lengths, dtype=float)
        np.maximum.at(shift, chromosome, reach - position)
        np.maximum.at(end, chromosome, position + reach)
        lengths = end + shift
        near = position + shift[chromosome]
        spread = rng.uniform(-1, 1, len(candidate_chromosome)) * np.repeat(reach, per_locus)
        candidate_position = np.maximum(np.repeat(near, per_locus) + spread, 0.0)
    order = np.lexsort((candidate_position, candidate_chromosome))
    return LinkageMap(
        candidate_chromosome[order], candidate_position[order], np.asarray(lengths, float), near
    )


def gamete_choice(linkage: LinkageMap, n_gametes: int, rng: np.random.Generator) -> np.ndarray:
    """Which parental haplotype each gamete takes at each locus, after crossing over.

    Args:
        linkage: The loci's map.
        n_gametes: Number of meioses.
        rng: Random generator.

    Returns:
        (n_gametes, L) bool, True where the gamete copies the parent's second haplotype.
    """
    choice = np.empty((n_gametes, linkage.n_loci), dtype=bool)
    bounds = np.searchsorted(linkage.chromosome, np.arange(linkage.n_chromosomes + 1))
    for c in range(linkage.n_chromosomes):
        lo, hi = bounds[c], bounds[c + 1]
        positions = linkage.position[lo:hi]
        start = rng.integers(0, 2, n_gametes, dtype=np.int32)
        counts = rng.poisson(linkage.lengths[c], n_gametes)
        gamete = np.repeat(np.arange(n_gametes), counts)
        crossover = rng.random(len(gamete)) * linkage.lengths[c]
        # A crossover at u switches haplotype for every locus beyond u: mark the first such
        # locus, then a running count of marks gives the number of switches before each locus.
        first_beyond = np.searchsorted(positions, crossover, side="right")
        switches = np.zeros((n_gametes, hi - lo + 1), dtype=np.int32)
        np.add.at(switches, (gamete, first_beyond), 1)
        parity = np.cumsum(switches[:, : hi - lo], axis=1) & 1
        choice[:, lo:hi] = (parity ^ start[:, None]).astype(bool)
    return choice


def linkage_ratio(n_chromosomes: int) -> float:
    """Expected N̂e / Ne of LD estimates under physical linkage (Waples, Larson & Waples 2016).

    Eq. 1a, read in full: the harmonic mean of N̂e / Ne across their simulations is
    0.098 + 0.219 ln(Chr) for Chr haploid chromosomes of 100 cM (fitted for Chr 2-64, R² 0.97,
    with only a negligible dependence on Ne and S).

    Args:
        n_chromosomes: Haploid chromosome number (>= 2, the fitted range starts at 2).

    Returns:
        The ratio.

    Raises:
        ValueError: If n_chromosomes < 2 (outside the fitted range, and the ratio nears zero).
    """
    if n_chromosomes < 2:
        raise ValueError(f"the correction is fitted for 2-64 chromosomes, got {n_chromosomes}")
    return 0.098 + 0.219 * float(np.log(n_chromosomes))


def linkage_corrected_ne(ne_hat: float, n_chromosomes: int) -> float:
    """Remove the expected downward bias of LD Ne from physical linkage: divide by `linkage_ratio`.

    Args:
        ne_hat: Naive LD estimate (may be inf).
        n_chromosomes: Haploid chromosome number (>= 2, the fitted range starts at 2).

    Returns:
        The corrected estimate.

    Raises:
        ValueError: If n_chromosomes < 2 (the ratio is outside the fitted range and near zero).
    """
    return ne_hat / linkage_ratio(n_chromosomes)


DTWF_GENERATIONS = 200  # exact Wright-Fisher above the founders, where lineages are many


def sample_genotypes(
    pedigree: "Pedigree", linkage: LinkageMap, rng: np.random.Generator
) -> list[np.ndarray]:
    """Genotypes of the sampled individuals at linked loci, by msprime through the pedigree.

    Only the sampled genomes are simulated (Wakeley et al. 2012; the backward-time equivalent
    of the forward recording and recapitation of Haller et al. 2019, as Waples, Waples & Ward
    2022 do): the fixed-pedigree model of msprime (the program: Baumdicker et al. 2022) traces the
    samples' lineages back through our pedigree (Mendelian transmission with crossing
    over), then the population's earlier history continues above the founders at the founders'
    size N (the discrete-time Wright-Fisher model for `DTWF_GENERATIONS` generations, then the
    standard coalescent: Nelson et al. 2020). Each chromosome is its own run: unlinked
    chromosomes have independent genealogies.

    Loci sit where the caller placed them (`place_loci`, `place_on_map`); each chromosome's msprime
    genome has one discrete site per locus, with a breakpoint between neighbouring sites at the
    recombination fraction of their genetic distance (Haldane 1919, eq. 3). Each site carries one
    mutation, and only on the part of its genealogy older than the founders (no mutation arises
    inside the pedigree, as in the unlinked training simulator, whose loci all segregate in
    the founders).
    The branch is drawn in proportion to that founder-era length, and the site is kept
    with probability proportional to the total founder-era length T_s of its genealogy, as infinite-
    sites mutation would weight it; a site not kept is returned monomorphic, so it fails the
    polymorphism filter like any other locus.

    Args:
        pedigree: The pedigree (`wright_fisher.Pedigree`); generation 0 holds the founders.
        linkage: The loci's map (loci ordered by chromosome and position).
        rng: Random generator (seeds msprime).

    Returns:
        One (S_i, L) int8 0/1/2 genotype matrix per sample, loci in the map's order.

    Raises:
        ImportError: If msprime is not installed.
        RuntimeError: If a genealogy has more than one root (an unfinished simulation).
    """
    try:
        import msprime
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError("msprime is needed for linked loci") from error
    n_loci, n_chromosomes = linkage.n_loci, linkage.n_chromosomes
    tables, n_samples = _pedigree_tables(pedigree, msprime)
    founder_time = float(len(pedigree.parents))
    weight = np.zeros(n_loci)
    carriers = np.zeros((n_samples, n_loci), np.uint8)
    bounds = np.searchsorted(linkage.chromosome, np.arange(n_chromosomes + 1))
    for c in range(n_chromosomes):
        start, stop = bounds[c], bounds[c + 1]
        if start == stop:
            continue
        recombination = (1 - np.exp(-2 * np.diff(linkage.position[start:stop]))) / 2
        # A breakpoint at integer j (between sites j - 1 and j) takes its probability from
        # the rate on [j, j + 1); a Poisson rate -ln(1 - c) gives at least one with
        # probability c. The rate on [0, 1) is unused.
        rate_map = msprime.RateMap(
            position=np.arange(stop - start + 1, dtype=float),
            rate=np.concatenate([[0.0], -np.log1p(-recombination)]),
        )
        # sim_ancestry copies its initial state, so one set of pedigree tables serves every
        # chromosome with only its length changed.
        tables.sequence_length = float(stop - start)
        through = msprime.sim_ancestry(
            initial_state=tables,
            model="fixed_pedigree",
            recombination_rate=rate_map,
            discrete_genome=True,
            random_seed=int(rng.integers(1, 2**31)),
        )
        ancestry = msprime.sim_ancestry(
            initial_state=through,
            population_size=pedigree.breeders,
            recombination_rate=rate_map,
            discrete_genome=True,
            model=[
                msprime.DiscreteTimeWrightFisher(duration=DTWF_GENERATIONS),
                msprime.StandardCoalescent(),
            ],
            random_seed=int(rng.integers(1, 2**31)),
        ).simplify()
        weight[start:stop], carriers[:, start:stop] = _founder_era_mutations(
            ancestry, founder_time, rng
        )
    kept = rng.random(n_loci) * weight.max() < weight
    carriers[:, ~kept] = 0
    members = np.cumsum([0] + [2 * len(m) for m in pedigree.sample_members])
    genotypes = [
        (carriers[lo:hi:2] + carriers[lo + 1 : hi : 2]).astype(np.int8)
        for lo, hi in pairwise(members)
    ]
    return genotypes


def _pedigree_tables(pedigree: "Pedigree", msprime) -> tuple:
    """Pedigree tables (msprime format) of the sampled individuals' ancestors.

    Generation g of the pedigree is at time T - g (generations before the last sample); the
    founders (generation 0) have unknown parents, so msprime continues above them. Individuals
    that are no sample's ancestor are left out: they cannot affect the samples' genealogies.
    Sample nodes come first-sample-first, individuals in `sample_members` order, two nodes each.

    Args:
        pedigree: The pedigree (`wright_fisher.Pedigree`).
        msprime: The msprime module (imported by the caller).

    Returns:
        The table collection and the number of sample nodes.
    """
    import tskit

    n_generations = len(pedigree.parents)
    sampled = dict(zip(pedigree.sample_generations, pedigree.sample_members, strict=True))
    keep: list[np.ndarray] = [np.empty(0, np.int64)] * (n_generations + 1)
    needed = np.zeros(pedigree.sizes[n_generations], bool)
    for g in range(n_generations, -1, -1):
        if g in sampled:
            needed[sampled[g]] = True
        keep[g] = np.flatnonzero(needed)
        if g:
            # Immigrants (parents -1) would mark the last individual; migration is refused
            # together with linkage (SimulatorConfig), so every parent here is a breeder.
            assert pedigree.parents[g - 1][keep[g]].min() >= 0
            needed = np.zeros(pedigree.sizes[g - 1], bool)
            needed[pedigree.parents[g - 1][keep[g]].ravel()] = True
    demography = msprime.Demography.isolated_model([pedigree.breeders])
    tables = msprime.PedigreeBuilder(demography).tables
    parents, times, is_sample, offset = [], [], [], 0
    row_of: list[np.ndarray] = []
    for g in range(n_generations + 1):
        rows = np.full(pedigree.sizes[g], -1, np.int64)
        rows[keep[g]] = np.arange(offset, offset + len(keep[g]))
        row_of.append(rows)
        if g == 0:
            parents.append(np.full((len(keep[g]), 2), -1, np.int64))
        else:
            parents.append(row_of[g - 1][pedigree.parents[g - 1][keep[g]]])
        times.append(np.full(len(keep[g]), float(n_generations - g)))
        chosen = sampled.get(g, np.empty(0, np.int64))
        is_sample.append(np.isin(keep[g], chosen))
        offset += len(keep[g])
    parents_all = np.concatenate(parents).astype(np.int32)
    tables.individuals.set_columns(
        flags=np.zeros(offset, np.uint32),
        parents=parents_all.ravel(),
        parents_offset=np.arange(0, 2 * offset + 1, 2, dtype=np.uint64),
    )
    sample_flags = np.where(np.concatenate(is_sample), tskit.NODE_IS_SAMPLE, 0)
    tables.nodes.set_columns(
        flags=np.repeat(sample_flags, 2).astype(np.uint32),
        time=np.repeat(np.concatenate(times), 2),
        population=np.zeros(2 * offset, np.int32),
        individual=np.repeat(np.arange(offset), 2).astype(np.int32),
    )
    return tables, int(2 * np.concatenate(is_sample).sum())


def _founder_era_mutations(
    ancestry, founder_time: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """One mutation per site on the founder-era part of its genealogy.

    Args:
        ancestry: Simplified msprime tree sequence of the sample nodes (samples 0..n-1), one
            discrete site per unit of sequence.
        founder_time: Time of the founders (generations before the last sample); only branch
            length older than this can carry a mutation.
        rng: Random generator.

    Returns:
        (sites,) founder-era length T_s of each site's genealogy, and the (samples, sites)
        uint8 carriers of each site's mutation (1 = derived allele).

    Raises:
        RuntimeError: If a genealogy has more than one root.
    """
    import tskit

    times = ancestry.nodes_time
    n_sites = int(ancestry.sequence_length)
    weight = np.zeros(n_sites)
    site_node = np.zeros(n_sites, np.int32)
    for tree in ancestry.trees():
        # Several roots (an unfinished genealogy) would leave the branches above them out.
        if tree.num_roots != 1:
            raise RuntimeError(f"genealogy at {tree.interval} has {tree.num_roots} roots")
        parent = tree.parent_array[:-1]  # the last entry is tskit's virtual root
        nodes = np.flatnonzero(parent >= 0)  # every node of this tree but its root
        lengths = times[parent[nodes]] - np.maximum(times[nodes], founder_time)
        lengths = np.maximum(lengths, 0.0)
        left, right = int(tree.interval.left), int(tree.interval.right)
        total = lengths.sum()
        if total == 0:
            # Every sample lineage meets in one founder: no founder-era branch, so no mutation
            # can segregate here. Weight 0 means the site is never kept (its node is unused).
            continue
        weight[left:right] = total
        site_node[left:right] = rng.choice(nodes, size=right - left, p=lengths / total)
    tables = ancestry.dump_tables()
    tables.sites.set_columns(
        position=np.arange(n_sites, dtype=float),
        ancestral_state=np.full(n_sites, ord("0"), np.int8),
        ancestral_state_offset=np.arange(n_sites + 1, dtype=np.uint32),
    )
    tables.mutations.set_columns(
        site=np.arange(n_sites, dtype=np.int32),
        node=site_node,
        derived_state=np.full(n_sites, ord("1"), np.int8),
        derived_state_offset=np.arange(n_sites + 1, dtype=np.uint32),
        time=np.full(n_sites, tskit.UNKNOWN_TIME),
    )
    carriers = tables.tree_sequence().genotype_matrix().T.astype(np.uint8)
    return weight, carriers
