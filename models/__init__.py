"""Surrogate models of the metasurface electromagnetic response."""

from .surrogate import SurrogateMLP, SurrogateCNN, build_model
from .train import (
    TargetNormalizer,
    build_dataloaders,
    Trainer,
    run_training,
    evaluate_on_test,
    measure_speedup,
)

__all__ = [
    "SurrogateMLP",
    "SurrogateCNN",
    "build_model",
    "TargetNormalizer",
    "build_dataloaders",
    "Trainer",
    "run_training",
    "evaluate_on_test",
    "measure_speedup",
]
