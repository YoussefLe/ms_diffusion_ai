"""Centralized configuration for the ms_diffusion_ai project.

All hyperparameters (physics, dataset, training, optimization) live here as
dataclasses so that every module shares a single source of truth and runs are
fully reproducible (seeds fixed for ``random``, ``numpy`` and ``torch``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from scipy import constants

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = BASE_DIR / "outputs"
DATA_DIR: Path = OUTPUT_DIR / "data"
MODEL_DIR: Path = OUTPUT_DIR / "models"
FIGURE_DIR: Path = OUTPUT_DIR / "figures"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
DEFAULT_SEED: int = 42


def seed_everything(seed: int) -> None:
    """Seed every RNG used across the project."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA device when available, CPU otherwise."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_output_dirs() -> None:
    """Create all output directories if missing."""
    for directory in (OUTPUT_DIR, DATA_DIR, MODEL_DIR, FIGURE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PhysicsConfig:
    """Electromagnetic / discretization parameters of the metasurface."""

    frequency_hz: float = 10.0e9
    #: inter-cell spacing expressed as a fraction of the wavelength (d = dx * lambda)
    dx_factor: float = 0.5
    dy_factor: float = 1.0  # only used in 2D, relative to dx (dy = dy_factor * dx)
    n_theta_1d: int = 181   # theta in [-pi/2, pi/2]
    n_theta_2d: int = 91    # theta in [0, pi/2]
    n_phi_2d: int = 180     # phi in [0, 2*pi)

    @property
    def wavelength(self) -> float:
        """Wavelength (m) of the carrier."""
        return constants.c / self.frequency_hz

    @property
    def dx(self) -> float:
        """Cell pitch along x (m)."""
        return self.dx_factor * self.wavelength

    @property
    def dy(self) -> float:
        """Cell pitch along y (m), equal to dx by default."""
        return self.dy_factor * self.dx

    @property
    def k(self) -> float:
        """Wavenumber (rad/m)."""
        return 2.0 * np.pi / self.wavelength


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataConfig:
    """Dataset generation parameters."""

    samples: int = 10000
    chunk_size: int = 512
    # Fractions of each pattern family (must sum to 1).
    frac_random: float = 0.5
    frac_blocks: float = 0.25
    frac_symmetric: float = 0.25
    # Train / validation / test ratios (must sum to 1). The split is performed
    # BEFORE any target normalization to avoid data leakage.
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = DEFAULT_SEED


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainConfig:
    """Neural-network surrogate training parameters."""

    model_name: str = "cnn"  # "mlp" or "cnn"
    batch_size: int = 128
    learning_rate: float = 1e-3
    epochs: int = 50
    patience: int = 12
    weight_decay: float = 1e-4
    dropout: float = 0.1
    hidden_dim: int = 256
    # Loss weights for (rcsr_db, uniformity, radiation pattern).
    loss_weights: Tuple[float, float, float] = (5.0, 1.0, 0.2)
    num_workers: int = 0


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OptConfig:
    """Design-optimization parameters (genetic algorithm + surrogate-assisted)."""

    ga_population: int = 64
    ga_generations: int = 60
    ga_crossover_rate: float = 0.9
    ga_mutation_rate: float = 0.1
    ga_tournament_k: int = 3
    #: mutation : nombre MAXIMAL de bits inverses par enfant (tire entre 1 et cette valeur).
    #: 0 = ancien comportement (chaque bit inverse avec la probabilite ga_mutation_rate).
    ga_mutation_bits: int = 0
    #: croisement : "uniform" (ancien) ou "block" (echange d'un rectangle en 2D / d'un segment en 1D)
    ga_crossover_mode: str = "uniform"
    #: nombre de meilleurs individus recopies tels quels a chaque generation (elitisme)
    ga_n_elite: int = 1
    sa_pool: int = 4096          # candidates scored per surrogate round
    sa_rounds: int = 6           # evolutionary rounds using the surrogate
    sa_elite: int = 64
    sa_topk: int = 64            # top-K candidates re-validated with physics
    sa_flip_fraction: float = 0.125
    sa_new_random_frac: float = 0.1
    seed: int = DEFAULT_SEED


# ---------------------------------------------------------------------------
# Top-level configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """Top-level configuration aggregating every sub-config."""

    mode: str  # "1D" or "2D"
    size: int  # N (1D) or M = N (2D)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    data: DataConfig = field(default_factory=lambda: DataConfig(samples=10000))
    train: TrainConfig = field(default_factory=TrainConfig)
    opt: OptConfig = field(default_factory=OptConfig)

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------
    @property
    def is_1d(self) -> bool:
        return self.mode == "1D"

    @property
    def grid_shape(self) -> Tuple[int, ...]:
        """Logical shape of the metasurface: (N,) in 1D, (M, N) in 2D."""
        if self.is_1d:
            return (self.size,)
        return (self.size, self.size)

    @property
    def num_cells(self) -> int:
        """Total number of elementary cells."""
        return int(np.prod(self.grid_shape))

    @property
    def n_theta(self) -> int:
        return self.physics.n_theta_1d if self.is_1d else self.physics.n_theta_2d

    @property
    def n_phi(self) -> int:
        return 1 if self.is_1d else self.physics.n_phi_2d

    @property
    def n_angles(self) -> int:
        """Total number of angular samples of the full grid."""
        return self.n_theta * self.n_phi

    @property
    def pattern_strides(self) -> Tuple[int, int]:
        """(theta stride, phi stride) used to downsample the stored pattern."""
        return (2, 1) if self.is_1d else (3, 3)

    @property
    def pattern_shape(self) -> Tuple[int, int]:
        """Shape of the downsampled radiation-pattern target (n_theta, n_phi)."""
        st, sp = self.pattern_strides
        n_th = (self.n_theta + st - 1) // st  # ceil division (strided slicing)
        n_ph = (self.n_phi + sp - 1) // sp
        return (n_th, n_ph)

    @property
    def pattern_dim(self) -> int:
        """Flattened dimension of the downsampled pattern target."""
        return int(np.prod(self.pattern_shape))

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        mode: str,
        size: int,
        samples: int = 10000,
        model: str = "cnn",
        epochs: int = 50,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        seed: int = DEFAULT_SEED,
    ) -> "Config":
        """Build a complete configuration from CLI-style arguments."""
        if mode not in ("1D", "2D"):
            raise ValueError(f"mode must be '1D' or '2D', got {mode!r}")
        if size < 2:
            raise ValueError(f"size must be >= 2, got {size}")
        if model not in ("mlp", "cnn"):
            raise ValueError(f"model must be 'mlp' or 'cnn', got {model!r}")
        return cls(
            mode=mode,
            size=size,
            physics=PhysicsConfig(),
            data=DataConfig(samples=samples, seed=seed),
            train=TrainConfig(
                model_name=model,
                batch_size=batch_size,
                learning_rate=learning_rate,
                epochs=epochs,
            ),
            opt=OptConfig(seed=seed),
        )

    def with_overrides(self, **kwargs: Dict[str, object]) -> "Config":
        """Return a copy of this configuration with updated fields."""
        return replace(self, **kwargs)

    def data_file(self) -> Path:
        return DATA_DIR / f"dataset_{self.mode}_{self.size}_{self.data.samples}.npz"

    def model_file(self) -> Path:
        return MODEL_DIR / "best_model.pt"
