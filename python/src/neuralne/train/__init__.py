"""Training pipeline: simulate while training, core budget, stopping rules."""

from neuralne.train.data import (
    VALIDATION_SEED,
    BatchStream,
    CachedStream,
    Featurizer,
    SimulationStream,
    collate,
    encode,
)
from neuralne.train.loop import (
    CoreBudget,
    TrainableModel,
    TrainConfig,
    TrainResult,
    evaluate,
    make_loader,
    materialize,
    train,
)

__all__ = [
    "VALIDATION_SEED",
    "BatchStream",
    "CachedStream",
    "CoreBudget",
    "Featurizer",
    "SimulationStream",
    "TrainConfig",
    "TrainResult",
    "TrainableModel",
    "collate",
    "encode",
    "evaluate",
    "make_loader",
    "materialize",
    "train",
]
