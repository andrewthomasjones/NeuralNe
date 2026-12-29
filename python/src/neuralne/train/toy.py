"""A small summary-statistic posterior for testing and benchmarking the training pipeline.

Not the NPE network: it exists so the pipeline can be exercised and timed
on a model that actually learns. It computes a few classic drift summaries per sample (mean r^2
between loci minus its 1/S sampling expectation, heterozygosity, and, for temporal designs, the
allele-frequency change between the first and last sample), then fits a Gaussian on log10 Ne.
"""

import math

import torch
from torch import nn

Batch = dict[str, torch.Tensor]


def drift_summaries(genotypes: torch.Tensor) -> torch.Tensor:
    """Per-sample drift summaries from encoded genotypes.

    Args:
        genotypes: (B, k, S, L) int8, 0/1/2 with -1 for missing or padding.

    Returns:
        (B, k * 2 + 1) float: per sample log(max(mean r^2 - 1/S, 1e-4)) and mean
        heterozygosity, then log of the mean squared frequency change between the first and last
        sample (0 for one-sample designs).
    """
    observed = (genotypes >= 0).float()
    x = genotypes.float().clamp(min=0) * observed
    n_obs = observed.sum(dim=2).clamp(min=1)  # (B, k, L)
    freq = x.sum(dim=2) / (2 * n_obs)
    # Centre on the locus mean; missing entries become 0, which adds no covariance.
    centred = (x - 2 * freq.unsqueeze(2)) * observed
    sd = centred.pow(2).sum(dim=2).div(n_obs).sqrt().clamp(min=1e-6)
    z = centred / sd.unsqueeze(2)
    s_eff = n_obs.mean(dim=2)  # (B, k)
    gram = torch.einsum("bksl,bksm->bklm", z, z) / s_eff[..., None, None]
    n_loci = gram.shape[-1]
    off_diagonal = gram.pow(2).sum(dim=(-1, -2)) - gram.diagonal(dim1=-2, dim2=-1).pow(2).sum(-1)
    r2 = off_diagonal / (n_loci * (n_loci - 1))
    ld = torch.log((r2 - 1 / s_eff).clamp(min=1e-4))
    het = ((x == 1).float().sum(dim=2) / n_obs).mean(dim=-1)
    shift = (freq[:, -1] - freq[:, 0]).pow(2).mean(dim=-1, keepdim=True)
    one_sample = genotypes.shape[1] == 1
    temporal = torch.zeros_like(shift) if one_sample else torch.log(shift.clamp(min=1e-6))
    return torch.cat([ld, het, temporal], dim=1)


class ToyPosterior(nn.Module):
    """Gaussian posterior on log10 Ne from drift summaries, via a small MLP.

    Args:
        n_samples: Samples per dataset (k) of the design.
        hidden: Width of the hidden layers.
    """

    def __init__(self, n_samples: int, hidden: int = 32) -> None:
        """Build the MLP (see the class docstring)."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * n_samples + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and log standard deviation of log10 Ne.

        Args:
            batch: Batch with `genotypes`.

        Returns:
            (mean, log_sd), each of shape (B,).
        """
        out = self.net(drift_summaries(batch["genotypes"]))
        return out[:, 0] + 2.0, out[:, 1]  # centre near log10 Ne = 2, mid-prior

    def loss(self, batch: Batch) -> torch.Tensor:
        """Mean Gaussian negative log-likelihood of the true log10 Ne.

        Args:
            batch: Batch with `genotypes` and `target`.

        Returns:
            Scalar loss.
        """
        mean, log_sd = self(batch)
        z = (batch["target"] - mean) / log_sd.exp()
        return (0.5 * z.pow(2) + log_sd + 0.5 * math.log(2 * math.pi)).mean()
