"""Physics sub-package: array-factor simulation and analytic benchmarks."""

from .array_factor import (
    build_phase_matrix,
    compute_af,
    compute_power,
    pattern_metrics,
    evaluate_patterns,
    full_power,
    downsample_power,
    power_to_grid,
    db_pattern,
)
from .benchmarks import build_benchmarks
from .exact_judge import (
    ExactJudge1D,
    ExactJudge2D,
    ExactMetrics,
    build_exact_judge,
    bits_to_currents,
    penalized_dmax,
    seuil_eta_effectif,
)
from .reference_codes import (
    rudin_shapiro_1d,
    rudin_shapiro_2d,
    outer_product_2d,
)

__all__ = [
    "build_phase_matrix",
    "compute_af",
    "compute_power",
    "pattern_metrics",
    "evaluate_patterns",
    "full_power",
    "downsample_power",
    "power_to_grid",
    "db_pattern",
    "build_benchmarks",
    "ExactJudge1D",
    "ExactJudge2D",
    "ExactMetrics",
    "build_exact_judge",
    "bits_to_currents",
    "penalized_dmax",
    "seuil_eta_effectif",
    "rudin_shapiro_1d",
    "rudin_shapiro_2d",
    "outer_product_2d",
]
