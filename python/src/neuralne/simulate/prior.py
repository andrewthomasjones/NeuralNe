"""Prior over Ne for training simulations."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LogUniformPrior:
    """Log-uniform prior on Ne over [low, high].

    The default range 10-2000 is the provisional basic setup;
    it is config, so wider or literature-based ranges need no code change. Equal bounds give a
    fixed Ne (the benchmark's fixed-Ne cells).

    Attributes:
        low: Smallest Ne.
        high: Largest Ne.
    """

    low: float = 10.0
    high: float = 2000.0

    def __post_init__(self) -> None:
        """Validate the bounds.

        Raises:
            ValueError: If the bounds are not 2 <= low <= high.
        """
        if not 2 <= self.low <= self.high:
            raise ValueError(f"need 2 <= low <= high, got low={self.low}, high={self.high}")

    def sample(self, rng: np.random.Generator, size: int | None = None) -> float | np.ndarray:
        """Draw Ne values.

        Args:
            rng: Random generator.
            size: Number of draws; None for a single float.

        Returns:
            One Ne (float) or an array of them.
        """
        draw = rng.uniform(math.log10(self.low), math.log10(self.high), size=size)
        return float(10**draw) if size is None else 10**draw
