"""Posterior network for log10 Ne, assembled from a `NetConfig`.

One of the main inspirations for this code and its architecture is Min et al. (2026), neural
posterior estimation for population genetics. As there, a network that learns features from
genotypes feeds a conditional density estimator, and the two are trained together on simulations
from the prior. Here the features come from branches built on linkage disequilibrium, drift and
kinship, and the density is a mixture of normals (a mixture density network, Bishop 1994) where
theirs is a normalizing flow; and what is estimated is the realized Ne of the simulated pedigree,
not the number drawn from the prior.

One-sample designs use the per-sample branches below. Temporal designs (k samples, fixed gaps)
apply the same per-sample branches to every sample with shared weights, concatenate their
outputs in sample order, and add branches that compare consecutive samples:
- drift: per-locus allele-frequency change between samples (the temporal method's signal),
  encoded and pooled, plus an Fs'-like statistic (after Jorde & Ryman 2007) and log gap as scalars.
- cross: leading singular values of the between-sample genomic relationship matrix; close
  relatives across samples (more of them in small populations) show up as large values.

Every branch is exactly invariant to the order of individuals (statistics are means over
individuals). Pooling over loci and locus pairs makes the network symmetric in the loci too, but
the LD pairs come from fixed blocks of locus positions, so reordering loci changes which pairs
are used: invariance over loci holds in distribution (loci are exchangeable), not exactly.
Branches:
- ld: learned "Gram" layer. Each genotype becomes a few channels (standardised genotype plus
  learned functions of it); for every pair of loci within fixed blocks of loci, the channels
  are multiplied and averaged over individuals (a learned generalisation of r), then encoded
  per pair and pooled.
- locus: per-locus allele frequency, heterozygosity and Fis, encoded and pooled (DeepSets,
  Zaheer et al. 2017, with the mean and maximum in place of their sum).
- kinship: leading eigenvalues of the individuals' genomic relationship matrix (VanRaden 2008,
  method 2); relatedness from a small population shows up as eigenvalues above those that sampling
  noise alone gives (as population structure does: Patterson et al. 2006).
- scalars: the summary statistics of ONeSAMP 3.0 (Hong et al. 2024, eq. 1 to 5), slightly changed:
  r^2 (its excess over 1/S), heterozygosity, Fis, mean and variance of individual homozygosity.
With `map_input` (a known linkage map) the LD pairs also get their
same-chromosome indicator and recombination fraction, and the scalars split excess r^2 into
same- and different-chromosome pairs.
Their outputs are concatenated, normalised (layer normalisation, Ba et al. 2016) and passed through
an MLP trunk to a Gaussian-mixture posterior on log10 Ne.
"""

import itertools
import math

import numpy as np
import torch
from torch import nn

from neuralne.design import SamplingDesign
from neuralne.nets.config import NetConfig
from neuralne.nets.mixture import Mixture

Batch = dict[str, torch.Tensor]
PRIOR_CENTRE = 2.0  # log10 Ne at the middle of the default 10-2000 prior; initial mixture centre


def mlp(sizes: list[int], final_activation: bool = True) -> nn.Sequential:
    """Fully connected network with SiLU activations (Hendrycks & Gimpel 2016).

    Args:
        sizes: Layer widths, input first.
        final_activation: Whether the last layer is followed by an activation.

    Returns:
        The network.
    """
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        layers.append(nn.Linear(a, b))
        if final_activation or i < len(sizes) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class BlockPairs(nn.Module):
    """Products over all locus pairs within fixed blocks of loci, via batched matrix products.

    Gathering P random pairs costs memory-bound gathers and scatters (250-840 ms per step at
    batch 64); computing all pairs inside small blocks of loci does the same arithmetic per pair
    as BLAS matrix products (47-150 ms). Pairs sharing a locus are only weakly correlated for
    unlinked loci, so little information is lost. Blocks hold distinct loci; when the design has
    too few loci for distinct blocks, loci are reused across blocks.

    Args:
        n_loci: Loci in the design.
        block_size: Loci per block (capped at n_loci).
        target_pairs: Approximate number of pairs; blocks are added until it is reached.
        seed: Seed for assigning loci to blocks.
    """

    def __init__(self, n_loci: int, block_size: int, target_pairs: int, seed: int) -> None:
        """Fix the block assignment (see the class docstring)."""
        super().__init__()
        self.block_size = min(block_size, n_loci)
        per_block = self.block_size * (self.block_size - 1) // 2
        self.n_blocks = max(1, math.ceil(target_pairs / per_block))
        needed = self.n_blocks * self.block_size
        rng = np.random.default_rng(seed)
        order = np.concatenate([rng.permutation(n_loci) for _ in range(math.ceil(needed / n_loci))])
        self.register_buffer("loci", torch.from_numpy(order[:needed].astype(np.int64)))
        upper = torch.triu_indices(self.block_size, self.block_size, offset=1)
        self.register_buffer("upper", upper)
        self.n_pairs = self.n_blocks * per_block

    def loci_of_pairs(self) -> torch.Tensor:
        """Locus indices of every pair, in output order.

        Returns:
            (P, 2) locus indices.
        """
        blocks = self.loci.view(self.n_blocks, self.block_size)
        return torch.stack([blocks[:, self.upper[0]], blocks[:, self.upper[1]]], -1).reshape(-1, 2)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Sum over individuals of value products for every within-block pair.

        Args:
            values: (B, S, L, K) per-genotype channels.

        Returns:
            (B, P, K) sums over individuals of products for each pair and channel.
        """
        b, s, _, k = values.shape
        blocks = values.index_select(2, self.loci).reshape(b, s, self.n_blocks, self.block_size, k)
        blocks = blocks.permute(0, 4, 2, 3, 1)  # (B, K, G, M, S)
        products = blocks @ blocks.transpose(-1, -2)  # (B, K, G, M, M)
        pairs = products[..., self.upper[0], self.upper[1]]  # (B, K, G, M(M-1)/2)
        return pairs.reshape(b, k, -1).transpose(1, 2)


class Standardised:
    """Per-dataset genotype standardisation shared by the branches.

    Attributes:
        observed: (B, S, L) 1.0 where a genotype is called and the individual present.
        genotypes: (B, S, L) genotypes as float, 0 where unobserved.
        n_obs: (B, L) called individuals per locus (at least 1).
        freq: (B, L) allele frequency.
        z: (B, S, L) standardised genotypes, 0 where unobserved.
        het: (B, S, L) 1.0 for heterozygotes.
        n_individuals: (B,) individuals present.
        complete: True if no genotype is missing and no individual is padding, so counts of
            shared observations are constants and their matrix products can be skipped.
        chromosome: (B, L) chromosome index of each locus for a `map_input` network (set by
            `NeNetwork`), else None.
        position: (B, L) position in Morgans, -1 where unknown; set with `chromosome`.
    """

    chromosome: torch.Tensor | None = None
    position: torch.Tensor | None = None

    def __init__(self, genotypes: torch.Tensor, present: torch.Tensor) -> None:
        """Standardise one sample per dataset.

        Args:
            genotypes: (B, S, L) int8, 0/1/2 with -1 for missing or padding.
            present: (B, S) bool, real individuals.
        """
        self.observed = ((genotypes >= 0) & present.unsqueeze(-1)).float()
        self.genotypes = genotypes.clamp(min=0).float() * self.observed
        self.n_obs = self.observed.sum(1).clamp(min=1)
        self.freq = self.genotypes.sum(1) / (2 * self.n_obs)
        sd = (2 * self.freq * (1 - self.freq)).clamp(min=1e-4).sqrt()
        self.z = (self.genotypes - 2 * self.freq.unsqueeze(1)) / sd.unsqueeze(1) * self.observed
        self.het = (genotypes == 1).float() * self.observed
        self.n_individuals = present.float().sum(1).clamp(min=1)
        self.complete = bool(self.observed.all())

    def shared_counts(self, pairs: "BlockPairs") -> torch.Tensor:
        """Individuals observed at both loci of every within-block pair.

        Args:
            pairs: The block layout.

        Returns:
            (B, P) counts, at least 2.
        """
        if self.complete:
            b, s, _ = self.observed.shape
            return self.observed.new_full((b, pairs.n_pairs), float(max(s, 2)))
        return pairs(self.observed.unsqueeze(-1))[..., 0].clamp(min=2)

    def pair_linkage(self, pairs: "BlockPairs") -> tuple[torch.Tensor, torch.Tensor]:
        """Same-chromosome indicator and recombination fraction of every within-block pair.

        Args:
            pairs: The block layout.

        Returns:
            (B, P) 1.0 for pairs on one chromosome, and (B, P) recombination fraction
            by Haldane's (1919, eq. 3) map function, 0.5 between chromosomes or where a position is
            unknown.

        Raises:
            ValueError: If the map has not been set.
        """
        if self.chromosome is None or self.position is None:
            raise ValueError("this network needs each locus's chromosome and position")
        a, b = pairs.loci_of_pairs().unbind(-1)
        same = self.chromosome[:, a] == self.chromosome[:, b]
        known = (self.position[:, a] >= 0) & (self.position[:, b] >= 0) & same
        distance = (self.position[:, a] - self.position[:, b]).abs()
        haldane = (1 - torch.exp(-2 * distance)) / 2
        recombination = torch.where(known, haldane, torch.full_like(haldane, 0.5))
        return same.float(), recombination


class LDBranch(nn.Module):
    """Learned LD over within-block locus pairs, pooled by mean and std."""

    def __init__(self, config: NetConfig, n_loci: int) -> None:
        """Build the branch.

        Args:
            config: Network config.
            n_loci: Loci in the design.
        """
        super().__init__()
        self.pairs = BlockPairs(n_loci, config.ld_block, config.ld_pairs, config.pair_seed)
        channels = 1 + config.ld_channels
        self.channel_net = (
            mlp([3, 16, config.ld_channels], final_activation=False) if config.ld_channels else None
        )
        self.map_input = config.map_input
        extra = 2 if config.map_input else 0  # same chromosome, recombination fraction
        self.pair_net = mlp([2 * channels + 3 + extra, config.ld_hidden, config.ld_out])
        self.out_dim = 2 * config.ld_out

    def forward(self, x: Standardised) -> torch.Tensor:
        """Encode LD.

        Args:
            x: Standardised genotypes.

        Returns:
            (B, out_dim) pooled pair features.
        """
        channels = x.z.unsqueeze(-1)  # (B, S, L, 1)
        if self.channel_net is not None:
            channels = torch.cat([channels, self._learned_channels(x)], -1)
        # Centre every channel per locus so products measure association, not means.
        channels = channels - channels.sum(1, keepdim=True) / x.n_obs[:, None, :, None]
        channels = channels * x.observed.unsqueeze(-1)
        n_both = x.shared_counts(self.pairs)  # (B, P)
        r = self.pairs(channels) / n_both.unsqueeze(-1)  # (B, P, K)
        minor = torch.minimum(x.freq, 1 - x.freq)
        a, b = self.pairs.loci_of_pairs().unbind(-1)
        parts = [
            r * n_both.sqrt().unsqueeze(-1),  # ~N(0, 1) per channel without LD
            n_both.unsqueeze(-1) * r.pow(2),  # ~chi2(1) without LD; drift shifts it up
            n_both.log().unsqueeze(-1) - math.log(50),
            minor[:, a].unsqueeze(-1) * 4,
            minor[:, b].unsqueeze(-1) * 4,
        ]
        if self.map_input:
            same, recombination = x.pair_linkage(self.pairs)
            parts += [same.unsqueeze(-1), 2 * recombination.unsqueeze(-1)]  # both in 0-1
        features = torch.cat(parts, -1)
        h = self.pair_net(features)
        return torch.cat([h.mean(1), h.std(1, unbiased=False)], -1)

    def _learned_channels(self, x: Standardised) -> torch.Tensor:
        """Learned channels of every genotype, evaluated once per locus and genotype value.

        A channel depends only on the genotype (0, 1 or 2) and its locus's allele frequency, so
        the network runs on a (B, L, 3) table and genotypes look their values up: 3 rows per
        locus instead of S, about 17x less work at S = 50.

        Args:
            x: Standardised genotypes.

        Returns:
            (B, S, L, ld_channels) channels, 0 where unobserved.
        """
        values = torch.arange(3, dtype=x.freq.dtype, device=x.freq.device)  # genotypes 0, 1, 2
        p = x.freq.unsqueeze(-1)  # (B, L, 1)
        sd = (2 * p * (1 - p)).clamp(min=1e-4).sqrt()
        z = (values - 2 * p) / sd  # (B, L, 3)
        het_dev = (values == 1).to(p.dtype) - 2 * p * (1 - p)
        table = self.channel_net(torch.stack([z, het_dev, z.pow(2) - 1], -1))  # (B, L, 3, K)
        onehot = torch.stack([x.genotypes == g for g in range(3)], -1).to(table.dtype)
        onehot = onehot * x.observed.unsqueeze(-1)  # (B, S, L, 3)
        return torch.einsum("bslg,blgk->bslk", onehot, table)


class LocusBranch(nn.Module):
    """Per-locus summaries encoded and pooled over loci by mean and max (DeepSets)."""

    def __init__(self, config: NetConfig) -> None:
        """Build the branch.

        Args:
            config: Network config.
        """
        super().__init__()
        self.net = mlp([3, config.locus_hidden, config.locus_out])
        self.out_dim = 2 * config.locus_out

    def forward(self, x: Standardised) -> torch.Tensor:
        """Encode the loci.

        Args:
            x: Standardised genotypes.

        Returns:
            (B, out_dim) pooled locus features.
        """
        expected = 2 * x.freq * (1 - x.freq)
        observed = x.het.sum(1) / x.n_obs
        fis = (1 - observed / expected.clamp(min=1e-3)).clamp(-1, 1)
        minor = torch.minimum(x.freq, 1 - x.freq)
        h = self.net(torch.stack([minor * 4, fis, observed * 2], -1))
        return torch.cat([h.mean(1), h.max(1).values], -1)


class KinshipBranch(nn.Module):
    """Leading eigenvalues of the genomic relationship matrix, encoded."""

    def __init__(self, config: NetConfig, sample_size: int) -> None:
        """Build the branch.

        Args:
            config: Network config.
            sample_size: Individuals per sample (S) in the design.
        """
        super().__init__()
        self.n_eigs = min(config.kinship_eigs, sample_size)
        self.net = mlp([self.n_eigs + 1, 2 * config.kinship_out, config.kinship_out])
        self.out_dim = config.kinship_out

    def forward(self, x: Standardised) -> torch.Tensor:
        """Encode the relationship spectrum.

        Args:
            x: Standardised genotypes.

        Returns:
            (B, out_dim) features.
        """
        if x.complete:
            pair_loci = float(x.observed.shape[-1])
        else:
            pair_loci = torch.bmm(x.observed, x.observed.transpose(1, 2)).clamp(min=1)
        grm = torch.bmm(x.z, x.z.transpose(1, 2)) / pair_loci  # (B, S, S)
        # eigvalsh is not differentiated (inputs carry no gradient) and is far more stable on
        # CPU in float64; matrices are at most a few hundred individuals across.
        eigenvalues = torch.linalg.eigvalsh(grm.double()).flip(-1)[:, : self.n_eigs].float()
        # Unrelated individuals give eigenvalues near 1 (plus sampling spread); scale by the
        # trace so the features are comparable across datasets.
        trace = grm.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).clamp(min=1e-3)
        features = torch.log(eigenvalues.clamp(min=1e-4) * x.n_individuals.unsqueeze(-1) / trace)
        n_loci = x.observed.shape[-1]
        log_l = torch.full_like(trace, math.log(n_loci) - math.log(300))
        return self.net(torch.cat([features, log_l], -1))


class ScalarBranch(nn.Module):
    """The summary statistics of ONeSAMP 3.0 (Hong et al. 2024), passed to the trunk as they are.

    They are fixed, not learned: mean expected heterozygosity (eq. 1), Fis (eq. 2), the mean and
    variance over individuals of multilocus homozygosity (eq. 3 and 4), and r^2 between loci
    (eq. 5). Unlike theirs, r^2 is over a sample of the locus pairs and given as the log of its
    excess over 1/S; Fis is one minus the ratio of the mean heterozygosities, not the mean of
    each locus's ratio; homozygosity is a share of the loci typed, not a count, and its variance is
    divided by S, not S - 1. Mean observed heterozygosity is added. r is standardised by the
    Hardy-Weinberg variance 2p(1 - p), without eq. 5's departure terms, so that r^2 is about 1/S
    without drift. For microsatellites the same formulas run over allele-indicator columns, not
    loci, so they are per-allele analogues, and some r^2 pairs are two alleles of one locus.

    With `map_input`, excess r^2 is also given separately for pairs on different chromosomes
    (free of physical linkage, the signal of the LD method) and on the same chromosome.
    """

    def __init__(self, config: NetConfig, n_loci: int) -> None:
        """Fix the locus blocks used for mean r^2 (blocks keep the cost linear in L).

        Args:
            config: Network config (`ld_pairs`, `pair_seed`, `map_input`).
            n_loci: Loci in the design.
        """
        super().__init__()
        self.pairs = BlockPairs(n_loci, config.ld_block, config.ld_pairs, config.pair_seed + 1)
        self.map_input = config.map_input
        self.out_dim = 8 if config.map_input else 6

    def forward(self, x: Standardised) -> torch.Tensor:
        """Compute the summaries.

        Args:
            x: Standardised genotypes.

        Returns:
            (B, out_dim) summaries, scaled to roughly unit range.
        """
        s = x.n_individuals
        n_both = x.shared_counts(self.pairs)
        r2 = (self.pairs(x.z.unsqueeze(-1))[..., 0] / n_both).pow(2)  # (B, P)
        # Without drift LD, E[r^2] is about 1/S; the excess has the Ne signal (Hill 1981, eq. 1-3).
        excess = r2 - 1 / n_both
        excess_r2 = torch.log(excess.mean(1).clamp(min=1e-5))
        n_loci = x.observed.shape[-1]
        expected = (2 * x.freq * (1 - x.freq)).mean(1)
        observed = (x.het.sum(1) / x.n_obs).mean(1)
        fis = 1 - observed / expected.clamp(min=1e-3)
        called = x.observed.sum(2).clamp(min=1)  # (B, S)
        homozygosity = (x.observed - x.het).sum(2) / called
        present = (x.observed.sum(2) > 0).float()
        mean_hom = (homozygosity * present).sum(1) / s
        var_hom = (((homozygosity - mean_hom.unsqueeze(1)) ** 2) * present).sum(1) / s
        summaries = [excess_r2 / 5, expected * 3, observed * 3, fis * 10, mean_hom]
        summaries.append(var_hom * n_loci)
        if self.map_input:
            same, _ = x.pair_linkage(self.pairs)
            for mask in (1 - same, same):
                # A dataset with no such pair gets the floor, as for a negative excess.
                mean = (excess * mask).sum(1) / mask.sum(1).clamp(min=1)
                summaries.append(torch.log(mean.clamp(min=1e-5)) / 5)
        return torch.stack(summaries, -1)


class DriftBranch(nn.Module):
    """Allele-frequency change between two samples, per locus and summarised (temporal method)."""

    def __init__(self, config: NetConfig) -> None:
        """Build the branch.

        Args:
            config: Network config.
        """
        super().__init__()
        self.net = mlp([5, config.drift_hidden, config.drift_out])
        self.out_dim = 2 * config.drift_out + 3

    def forward(self, a: Standardised, b: Standardised, gap: int) -> torch.Tensor:
        """Encode drift between consecutive samples a and b.

        Args:
            a: Earlier sample.
            b: Later sample.
            gap: Generations between them.

        Returns:
            (B, out_dim) features.
        """
        x, y = a.freq, b.freq  # (B, L)
        z = (x + y) / 2
        het = (z * (1 - z)).clamp(min=1e-4)
        # Per-locus standardised change; without drift it is about `sampling`, below (Nei & Tajima
        # 1981, eq. 14; Waples 1989).
        f_locus = (x - y).pow(2) / het
        n_a, n_b = a.n_obs, b.n_obs  # (B, L) called individuals
        sampling = 1 / (2 * n_a) + 1 / (2 * n_b)
        minor = torch.minimum(z, 1 - z)
        per_locus = torch.stack(
            [
                (f_locus / sampling).clamp(max=50).log1p(),
                (x - y) / het.sqrt(),
                minor * 4,
                sampling * 50,
                torch.full_like(z, math.log(gap)),
            ],
            -1,
        )
        h = self.net(per_locus)
        # An Fs'-like drift statistic after Jorde & Ryman (2007): their Plan II form (eq. 13)
        # with Fs from eq. 9, but without the 1 - 1/(2 S_t) factor, whatever the sampling plan
        # (under Plan I its mean is about (gap - 2) / (2 N)), and with one allele per microsatellite
        # locus left out. It is only a feature the network learns from; changing it would invalidate
        # trained models.
        fs = (x - y).pow(2).sum(1) / (z * (1 - z)).sum(1).clamp(min=1e-6)
        n_harm = 2 / (1 / a.n_individuals + 1 / b.n_individuals)
        fs_prime = (fs * (1 - 1 / (4 * n_harm)) - 1 / n_harm) / (1 + fs / 4)
        # Temporal-method-like Ne = gap / (2 Fs'); its log is a feature (clipped for Fs' <= 0).
        log_ne = torch.log(gap / (2 * fs_prime.clamp(min=1e-5)))
        scalars = torch.stack([log_ne / 5, fs * 10, torch.full_like(fs, math.log(gap))], -1)
        return torch.cat([h.mean(1), h.std(1, unbiased=False), scalars], -1)


class CrossBranch(nn.Module):
    """Singular values of the relationship matrix between two samples, encoded."""

    def __init__(self, config: NetConfig, sample_sizes: tuple[int, int]) -> None:
        """Build the branch.

        Args:
            config: Network config.
            sample_sizes: Individuals in the two samples.
        """
        super().__init__()
        self.n_svals = min(config.cross_svals, *sample_sizes)
        self.net = mlp([self.n_svals + 1, 2 * config.cross_out, config.cross_out])
        self.out_dim = config.cross_out

    def forward(self, a: Standardised, b: Standardised) -> torch.Tensor:
        """Encode the between-sample relationship spectrum.

        Args:
            a: Earlier sample.
            b: Later sample.

        Returns:
            (B, out_dim) features.
        """
        # Standardise both samples with pooled frequencies so relatedness is on one scale.
        count = a.n_obs + b.n_obs
        p = ((a.genotypes.sum(1) + b.genotypes.sum(1)) / (2 * count)).unsqueeze(1)  # (B, 1, L)
        sd = (2 * p * (1 - p)).clamp(min=1e-4).sqrt()
        za = (a.genotypes - 2 * p) / sd * a.observed
        zb = (b.genotypes - 2 * p) / sd * b.observed
        shared = torch.bmm(a.observed, b.observed.transpose(1, 2)).clamp(min=1)
        cross = torch.bmm(za, zb.transpose(1, 2)) / shared  # (B, Sa, Sb)
        # As for the kinship eigenvalues: no gradient flows here and float64 is more stable.
        svals = torch.linalg.svdvals(cross.double())[:, : self.n_svals].float()
        # Unrelated samples give only noise, whose squared singular values add up to about
        # Sa Sb / L; scale by the root of that.
        n_loci = a.observed.shape[-1]
        noise = torch.sqrt(a.n_individuals * b.n_individuals / n_loci).unsqueeze(-1)
        log_l = torch.full_like(noise, math.log(n_loci) - math.log(300))
        return self.net(torch.cat([torch.log(svals.clamp(min=1e-4) / noise), log_l], -1))


CHR_CENTRE = math.log(16)  # middle of the usual range of chromosome numbers (2-128)
CHR_SCALE = math.log(8)
SIZE_CENTRE = 3.5  # about ln 33 individuals
SIZE_SCALE = 1.0


def minor_allele_coding(genotypes: torch.Tensor) -> torch.Tensor:
    """Recode SNP genotypes to count each locus's minor allele, pooled over a dataset's samples.

    A locus whose counted allele has frequency above 1/2 among the observed genotypes is
    flipped (g -> 2 - g); missing and padding (-1) stay. A locus at exactly 1/2 is left as the
    data count it: there the numbers of 0s and 2s are equal, so no rule can choose a coding
    without depending on the order of individuals, and the network keeps its exact invariance
    to that order instead (such loci are rare).

    Args:
        genotypes: (B, k, S, L) int8 genotypes 0/1/2, -1 missing or padding.

    Returns:
        The recoded genotypes.
    """
    observed = genotypes >= 0
    zero = torch.zeros_like(genotypes)
    copies = torch.where(observed, genotypes, zero).sum((1, 2), dtype=torch.float32)
    count = observed.sum((1, 2), dtype=torch.float32)  # individuals; 2 count allele copies
    flip = copies > count  # frequency copies / (2 count) above 1/2
    mask = flip[:, None, None, :] & observed
    return torch.where(mask, 2 - genotypes, genotypes)


class NeNetwork(nn.Module):
    """Posterior network on log10 Ne for one sampling design (one-sample or temporal).

    Args:
        config: Architecture.
        design: Design the network is trained for (fixes k, the S_i, L and the gaps).
        prior: Training prior's (low, high) Ne, used only to place the initial mixture
            components when `config.centre_on_prior`. Without it the components start at
            log10 Ne = 2 +/- 1 as usual: right when loading saved weights, which replace the
            start; a caller training a `centre_on_prior` network must pass it.
    """

    def __init__(
        self,
        config: NetConfig,
        design: SamplingDesign,
        prior: tuple[float, float] | None = None,
    ) -> None:
        """Assemble the configured branches, trunk and mixture head.

        Raises:
            ValueError: If a `map_input` network is built for a microsatellite design (its
                columns are alleles, not loci on a map).
        """
        super().__init__()
        if config.map_input and design.is_microsat:
            raise ValueError("map_input is for SNP designs (microsatellites are unlinked)")
        self.config = config
        self.design = design
        builders = {
            "ld": lambda: LDBranch(config, design.n_columns),
            "locus": lambda: LocusBranch(config),
            "kinship": lambda: KinshipBranch(config, min(design.sample_sizes)),
            "scalars": lambda: ScalarBranch(config, design.n_columns),
        }
        # Module names for one sample are unchanged, so earlier one-sample models still load.
        self.branches = nn.ModuleDict({name: builders[name]() for name in config.branches})
        width = design.n_samples * sum(b.out_dim for b in self.branches.values())
        self.temporal = nn.ModuleDict()
        if design.n_samples > 1:
            # Consecutive pairs share one module per branch; their gaps enter as features.
            # The first pair's sizes fix the number of singular values for every pair. This is
            # safe only because batches pad every sample to the largest S (unequal sizes tested).
            pair_sizes = (design.sample_sizes[0], design.sample_sizes[1])
            temporal = {
                "drift": lambda: DriftBranch(config),
                "cross": lambda: CrossBranch(config, pair_sizes),
            }
            self.temporal = nn.ModuleDict({name: temporal[name]() for name in config.temporal})
            pairs = design.n_samples - 1
            width += pairs * sum(b.out_dim for b in self.temporal.values())
        # One LayerNorm per branch output, in the order `forward` concatenates them.
        self.branch_norms = nn.ModuleList()
        if config.branch_norm:
            dims = [b.out_dim for _ in range(design.n_samples) for b in self.branches.values()]
            dims += [b.out_dim for _ in range(design.n_samples - 1)
                     for b in self.temporal.values()]  # fmt: skip
            self.branch_norms = nn.ModuleList(nn.LayerNorm(d) for d in dims)
        if config.known_chromosomes:
            width += 1  # log chromosome number, centred (see `forward`)
        if config.sample_size_input:
            width += design.n_samples  # log individuals present per sample (see `forward`)
        self.norm = nn.LayerNorm(width)
        self.trunk = mlp([width] + [config.trunk_width] * config.trunk_depth)
        self.head = nn.Linear(config.trunk_width, 3 * config.components)
        with torch.no_grad():
            # Start the components spread over the prior so they don't all chase one mode.
            c = config.components
            centre, half = PRIOR_CENTRE, 1.0
            if config.centre_on_prior and prior is not None:
                low, high = math.log10(prior[0]), math.log10(prior[1])
                centre, half = (low + high) / 2, max((high - low) / 2, 0.1)
            self.head.bias[c : 2 * c] = centre + half * torch.linspace(-1.0, 1.0, c)

    def forward(self, batch: Batch) -> Mixture:
        """Posterior mixture for each dataset of a batch.

        Args:
            batch: Batch with `genotypes` (B, k, S, L) and `present` (B, k, S), and
                `chromosomes` (B,) for a network with `known_chromosomes`, or
                `locus_chromosome` and `locus_position` (B, L) for one with `map_input`.

        Returns:
            The posterior mixtures over log10 Ne.

        Raises:
            ValueError: If the network needs the chromosome number or the map and the batch
                lacks it.
        """
        genotypes = batch["genotypes"]
        if self.config.minor_allele and not self.design.is_microsat:
            genotypes = minor_allele_coding(genotypes)
        samples = [
            Standardised(genotypes[:, i], batch["present"][:, i])
            for i in range(self.design.n_samples)
        ]
        if self.config.map_input:
            if "locus_chromosome" not in batch or "locus_position" not in batch:
                raise ValueError("this network needs each locus's chromosome and position")
            for x in samples:  # temporal samples share their loci, so one map serves all
                x.chromosome = batch["locus_chromosome"].long()
                x.position = batch["locus_position"].float()
        features = [branch(x) for x in samples for branch in self.branches.values()]
        for i, gap in enumerate(self.design.gaps):
            a, b = samples[i], samples[i + 1]
            for name, branch in self.temporal.items():
                features.append(branch(a, b, gap) if name == "drift" else branch(a, b))
        if self.branch_norms:
            features = [norm(f) for norm, f in zip(self.branch_norms, features, strict=True)]
        if self.config.known_chromosomes:
            if "chromosomes" not in batch or bool((batch["chromosomes"] < 1).any()):
                raise ValueError("this network needs the data's chromosome number (>= 1)")
            # ln Chr spans about 0-5 over real genomes; centre and scale it near unit range.
            log_chr = (torch.log(batch["chromosomes"].float()) - CHR_CENTRE) / CHR_SCALE
            features.append(log_chr.unsqueeze(-1))
        if self.config.sample_size_input:
            # ln S spans about 2.3-5.3 for 10-200 individuals; centred near unit range.
            for x in samples:
                features.append(((torch.log(x.n_individuals) - SIZE_CENTRE) / SIZE_SCALE)[:, None])
        features = torch.cat(features, -1)
        return Mixture.from_raw(self.head(self.trunk(self.norm(features))), self.config.components)

    def loss(self, batch: Batch) -> torch.Tensor:
        """Mean negative log posterior density of the true log10 Ne.

        This is the loss of neural posterior estimation. With many simulations from the prior and a
        flexible enough network, its minimum is the posterior (Papamakarios & Murray 2016,
        proposition 1).

        Args:
            batch: Batch with `genotypes`, `present` and `target`.

        Returns:
            Scalar loss.
        """
        return -self(batch).log_prob(batch["target"]).mean()
