"""Optimization sub-package (GA baseline + surrogate-assisted search)."""

from .optimizers import (
    OptimizationResult,
    ExactOptResult,
    genetic_algorithm,
    genetic_algorithm_exact,
    surrogate_assisted_optimization,
    compare_optimizers,
    physics_rcsr,
)
from .load_nn1 import (
    discover_sizes,
    load_sequences,
    load_matrix,
    load_matrix_metrics,
    load_refined_matrix,
    load_reference_dmax,
    load_base,
    load_nn1_model,
    nn1_inference_codes,
    warmstart_population_1d,
    warmstart_population_2d,
)
from .local_refine import refine_1d, refine_2d

__all__ = [
    "OptimizationResult",
    "ExactOptResult",
    "genetic_algorithm",
    "genetic_algorithm_exact",
    "surrogate_assisted_optimization",
    "compare_optimizers",
    "physics_rcsr",
    "discover_sizes",
    "load_sequences",
    "load_matrix",
    "load_matrix_metrics",
    "load_refined_matrix",
    "load_reference_dmax",
    "load_base",
    "load_nn1_model",
    "nn1_inference_codes",
    "warmstart_population_1d",
    "warmstart_population_2d",
    "refine_1d",
    "refine_2d",
]
