"""Missing-data patterns fitted to a dataset, for training on the data's own kind of missingness.

Uniform missingness (each genotype missing independently at one rate, `filters.add_missing`)
does not match real data, where missing calls cluster in some individuals (poor DNA) and some
loci (Reeves et al. 2016; Yi & Latch 2022). A few near-empty individuals can bias NPE trained on
uniform missingness low.

Model: genotype j of individual i is missing with probability
    p_ij = 1 / (1 + exp(-(a_i + b_j))),
a logistic model with one effect per individual (a_i, which carries the overall rate) and one
per locus (b_j, centred on 0). `fit_missingness` fits it to the data's mask by maximum
likelihood. Training does not reuse the data's exact mask: every simulated dataset resamples
each sample's individual effects and the locus effects with replacement from the fitted ones,
adds a little jitter to each, and shifts the whole dataset by a random amount, so the network
sees the data's spread of individual and locus missingness (near-empty individuals included,
about as often as in the data) without learning one particular mask (Wang et al. 2024 train
NPE with masks drawn from a distribution that should carry what is known of the pattern).
"""

import itertools

import numpy as np

from neuralne.simulate.filters import MISSING

# Logit-scale jitter: per individual and per locus, and one shift per dataset. About a quarter of
# a logit moves a 20% rate to roughly 16-24%, enough to cover the uncertainty of the fitted
# effects without blurring near-empty individuals into ordinary ones.
EFFECT_JITTER = 0.25
DATASET_SHIFT = 0.25
# Effects of individuals or loci with no (or all) missing calls diverge; clip them.
MAX_LOGIT = 10.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function.

    Args:
        x: Logits.

    Returns:
        Probabilities.
    """
    return 1 / (1 + np.exp(-x))


def _damped(step: np.ndarray) -> np.ndarray:
    """Limit Newton steps to one logit.

    A full Newton step from far out on the flat tail of the logistic overshoots, and rows can
    bounce between the clip bounds (a near-empty individual started at the overall rate did).

    Args:
        step: Newton steps.

    Returns:
        The steps clipped to [-1, 1].
    """
    return np.clip(step, -1.0, 1.0)


def fit_missingness(
    masks: list[np.ndarray], iterations: int = 500, tolerance: float = 1e-6
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Fit the individual and locus effects of the logistic missingness model.

    Alternating one-dimensional Newton steps (damped to one logit): each individual's effect
    is set so its expected number of missing calls matches the observed number, then each
    locus's, until both match.

    Args:
        masks: One (S_i, L) bool mask per sample (True = missing), the same L loci in all.
        iterations: Maximum alternating rounds.
        tolerance: Stop when every expected count is within this fraction of L (or of the
            number of individuals) of the observed count.

    Returns:
        Each sample's individual effects, and the locus effects (mean 0).

    Raises:
        ValueError: If no mask is given or the masks have different numbers of loci.
    """
    if not masks or len({m.shape[1] for m in masks}) != 1:
        raise ValueError("give one mask per sample, all over the same loci")
    mask = np.concatenate(masks).astype(float)
    n_individuals, n_loci = mask.shape
    row_counts, col_counts = mask.sum(1), mask.sum(0)
    overall = np.clip(mask.mean(), 1e-6, 1 - 1e-6)
    a = np.full(n_individuals, np.log(overall / (1 - overall)))
    b = np.zeros(n_loci)
    for _ in range(iterations):
        p = _sigmoid(a[:, None] + b[None, :])
        a -= _damped((p.sum(1) - row_counts) / np.maximum((p * (1 - p)).sum(1), 1e-9))
        a = np.clip(a, -MAX_LOGIT, MAX_LOGIT)
        p = _sigmoid(a[:, None] + b[None, :])
        b -= _damped((p.sum(0) - col_counts) / np.maximum((p * (1 - p)).sum(0), 1e-9))
        b = np.clip(b, -MAX_LOGIT, MAX_LOGIT)
        # The model only identifies a_i + b_j: keep loci centred, individuals carry the level.
        a, b = a + b.mean(), b - b.mean()
        p = _sigmoid(a[:, None] + b[None, :])
        rows_ok = np.abs(p.sum(1) - row_counts).max() <= tolerance * n_loci
        cols_ok = np.abs(p.sum(0) - col_counts).max() <= tolerance * n_individuals
        if rows_ok and cols_ok:
            break
    bounds = np.cumsum([0, *(len(m) for m in masks)])
    individuals = tuple(tuple(float(x) for x in a[lo:hi]) for lo, hi in itertools.pairwise(bounds))
    return individuals, tuple(float(x) for x in b)


def draw_individuals(
    fitted: tuple[tuple[float, ...], ...], rng: np.random.Generator
) -> tuple[tuple[float, ...], ...]:
    """One dataset's individual effects: resampled from the fitted ones, jittered and shifted.

    Args:
        fitted: Each sample's fitted individual effects.
        rng: Random generator.

    Returns:
        Each sample's effects for this dataset (same sample sizes).
    """
    shift = rng.normal(0, DATASET_SHIFT)
    drawn = []
    for effects in fitted:
        pool = np.asarray(effects)
        values = rng.choice(pool, len(pool)) + rng.normal(0, EFFECT_JITTER, len(pool)) + shift
        drawn.append(tuple(float(x) for x in values))
    return tuple(drawn)


def apply_missingness(
    samples: list[np.ndarray],
    individuals: tuple[tuple[float, ...], ...],
    loci: tuple[float, ...],
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Mask simulated samples with the logistic model.

    Every column gets a locus effect resampled from `loci` (with jitter), so any number of
    candidate loci can be masked before the MAF filter, as in the data.

    Args:
        samples: One (S_i, C) genotype matrix per sample, the same C columns in all.
        individuals: Each sample's individual effects (`draw_individuals`), S_i each.
        loci: Fitted locus effects to resample from.
        rng: Random generator.

    Returns:
        Copies with missing genotypes set to -1.

    Raises:
        ValueError: If the effects do not match the samples' sizes.
    """
    if len(individuals) != len(samples) or any(
        len(e) != len(s) for e, s in zip(individuals, samples, strict=True)
    ):
        raise ValueError("need one individual effect per individual of every sample")
    n_columns = samples[0].shape[1]
    col = rng.choice(np.asarray(loci), n_columns) + rng.normal(0, EFFECT_JITTER, n_columns)
    out = []
    for s, effects in zip(samples, individuals, strict=True):
        p = _sigmoid(np.asarray(effects)[:, None] + col[None, :])
        masked = s.copy()
        masked[rng.random(s.shape) < p] = MISSING
        out.append(masked)
    return out


def pattern_rate(individuals: tuple[tuple[float, ...], ...], loci: tuple[float, ...]) -> float:
    """Expected overall missing rate of a fitted pattern (before jitter).

    Args:
        individuals: Each sample's individual effects.
        loci: Locus effects.

    Returns:
        Mean of p_ij over every individual and locus.
    """
    a = np.concatenate([np.asarray(e) for e in individuals])
    return float(_sigmoid(a[:, None] + np.asarray(loci)[None, :]).mean())
