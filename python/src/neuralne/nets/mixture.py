"""Gaussian-mixture posterior on log10 Ne: density, CDF and quantiles.

The network gives the mixture's weights, means and standard deviations: a mixture density network
(Bishop 1994).
"""

import math
from dataclasses import dataclass

import torch

LOG_SD_RANGE = (-5.0, 2.0)  # keeps components from collapsing or exploding early in training


@dataclass
class Mixture:
    """A batch of Gaussian mixtures over y = log10 Ne.

    Attributes:
        log_weights: (B, C) log mixture weights (log-softmax of the logits).
        means: (B, C) component means.
        log_sds: (B, C) component log standard deviations.
    """

    log_weights: torch.Tensor
    means: torch.Tensor
    log_sds: torch.Tensor

    @classmethod
    def from_raw(cls, raw: torch.Tensor, components: int) -> "Mixture":
        """Split a (B, 3C) network output into mixture parameters.

        Args:
            raw: Network output: logits, means, log sds.
            components: Number of components C.

        Returns:
            The mixtures.
        """
        logits, means, log_sds = raw.split(components, dim=-1)
        return cls(torch.log_softmax(logits, -1), means, log_sds.clamp(*LOG_SD_RANGE))

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        """Log density at y.

        Args:
            y: (B,) values of log10 Ne.

        Returns:
            (B,) log densities.
        """
        z = (y.unsqueeze(-1) - self.means) / self.log_sds.exp()
        log_norm = -0.5 * z.pow(2) - self.log_sds - 0.5 * math.log(2 * math.pi)
        return torch.logsumexp(self.log_weights + log_norm, dim=-1)

    def cdf(self, y: torch.Tensor) -> torch.Tensor:
        """Cumulative probability at y (the PIT value when y is the truth).

        Args:
            y: (B,) or (B, Q) values of log10 Ne.

        Returns:
            Probabilities with the shape of y.
        """
        squeeze = y.dim() == 1
        y = y.unsqueeze(-1) if squeeze else y
        z = (y.unsqueeze(-1) - self.means.unsqueeze(1)) / self.log_sds.exp().unsqueeze(1)
        per_component = 0.5 * (1 + torch.erf(z / math.sqrt(2)))  # (B, Q, C)
        out = (per_component * self.log_weights.exp().unsqueeze(1)).sum(-1)
        return out.squeeze(-1) if squeeze else out

    def quantiles(self, probs: torch.Tensor, iterations: int = 60) -> torch.Tensor:
        """Quantiles by bisection on the CDF (a mixture has no closed-form inverse).

        Args:
            probs: (Q,) probabilities in (0, 1).
            iterations: Bisection steps; 60 halvings of a ~20-unit bracket reach float precision.

        Returns:
            (B, Q) quantiles of log10 Ne.
        """
        sds = self.log_sds.exp()
        low = (self.means - 10 * sds).min(-1).values.unsqueeze(-1).expand(-1, len(probs)).clone()
        high = (self.means + 10 * sds).max(-1).values.unsqueeze(-1).expand(-1, len(probs)).clone()
        target = probs.to(low).unsqueeze(0)
        for _ in range(iterations):
            mid = (low + high) / 2
            below = self.cdf(mid) < target
            low = torch.where(below, mid, low)
            high = torch.where(below, high, mid)
        return (low + high) / 2

    def mean(self) -> torch.Tensor:
        """Posterior mean of log10 Ne.

        Returns:
            (B,) means.
        """
        return (self.log_weights.exp() * self.means).sum(-1)
