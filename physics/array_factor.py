"""Fully vectorized array-factor computation for 1-bit coded metasurfaces.

Conventions
-----------
* A coded pattern is a binary array ``b`` with values in {0, 1}. Each cell
  applies a reflection coefficient ``exp(j*pi*b)`` i.e. +1 (phase 0) or -1
  (phase pi).
* 1D surface (N cells, spacing dx along x)::

      AF(theta) = sum_n exp(j*pi*b_n) * exp(j*k*n*dx*sin(theta))

  with theta in [-pi/2, pi/2].
* 2D surface (M x N cells)::

      AF(theta, phi) = sum_{m,n} exp(j*pi*b_{m,n})
        * exp(j*k*(m*dx*sin(theta)cos(phi) + n*dy*sin(theta)sin(phi)))

  with theta in [0, pi/2] and phi in [0, 2*pi).

The whole computation reduces to a single complex matrix product
``S @ E`` where ``S`` is the (+1/-1) phase matrix of the batch of patterns
and ``E`` is the (cells x angles) steering matrix, which makes batch
evaluation of thousands of patterns extremely fast.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from config import Config

# ---------------------------------------------------------------------------
# Angular grids
# ---------------------------------------------------------------------------


def theta_grid_1d(n: int) -> np.ndarray:
    """1D observation grid: theta in [-pi/2, pi/2] (broadside included)."""
    return np.linspace(-np.pi / 2.0, np.pi / 2.0, n)


def theta_grid_2d(n: int) -> np.ndarray:
    """2D observation grid: theta in [0, pi/2] (upper hemisphere)."""
    return np.linspace(0.0, np.pi / 2.0, n)


def phi_grid_2d(n: int) -> np.ndarray:
    """2D observation grid: phi in [0, 2*pi) (endpoint excluded)."""
    return np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)


# ---------------------------------------------------------------------------
# Steering (phase) matrix
# ---------------------------------------------------------------------------


def build_phase_matrix(cfg: Config) -> np.ndarray:
    """Precompute the steering matrix ``E`` of shape (num_cells, n_angles).

    ``E[c, t] = exp(j * phase(cell c, angle t))`` contains the geometrical
    phase of every cell for every observation angle; the array factor of a
    pattern is then the matrix product of its +/-1 phase row with ``E``.
    """
    phys = cfg.physics
    if cfg.is_1d:
        n = np.arange(cfg.size)
        theta = theta_grid_1d(phys.n_theta_1d)
        # (N, T) = exp(j*k*n*dx*sin(theta))
        E = np.exp(
            1j
            * phys.k
            * (n[:, None] * phys.dx)
            * np.sin(theta)[None, :]
        )
    else:
        m, n = cfg.size, cfg.size
        theta = theta_grid_2d(phys.n_theta_2d)
        phi = phi_grid_2d(phys.n_phi_2d)
        idx_m = np.arange(m)[:, None, None, None]  # (M,1,1,1)
        idx_n = np.arange(n)[None, :, None, None]  # (1,N,1,1)
        st = np.sin(theta)[None, None, :, None]    # (1,1,T,1)
        cp = np.cos(phi)[None, None, None, :]      # (1,1,1,P)
        sp = np.sin(phi)[None, None, None, :]      # (1,1,1,P)
        E = np.exp(
            1j
            * phys.k
            * (idx_m * phys.dx * st * cp + idx_n * phys.dy * st * sp)
        )  # (M, N, T, P)
        E = E.reshape(m * n, phys.n_theta_2d * phys.n_phi_2d)
    return np.ascontiguousarray(E, dtype=np.complex128)


# ---------------------------------------------------------------------------
# Batch array factor
# ---------------------------------------------------------------------------


def _flatten_bits(bits: np.ndarray, num_cells: int) -> np.ndarray:
    """Flatten bit patterns to (B, num_cells), inferring the batch size.

    Accepted shapes: a single pattern (N,), (M, N) or a batch (B, N) /
    (B, M, N). The total number of bits must be a multiple of ``num_cells``;
    a total of exactly ``num_cells`` bits is treated as one pattern.
    """
    arr = np.asarray(bits)
    if arr.size % num_cells != 0:
        raise ValueError(
            f"pattern has {arr.size} bits, not a multiple of {num_cells} cells"
        )
    batch = max(1, arr.size // num_cells)
    flat = arr.reshape(batch, -1)
    if not np.isin(flat, (0, 1)).all():
        raise ValueError("bits must contain only 0/1 values")
    return flat


def compute_af(bits: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Compute complex array factors.

    Args:
        bits: binary patterns, shape (B, N), (B, M, N) or (N,)/(M, N).
        E: steering matrix of shape (num_cells, n_angles).

    Returns:
        Complex array factors of shape (B, n_angles).
    """
    flat = _flatten_bits(bits, E.shape[0])
    s = 1.0 - 2.0 * flat.astype(np.float64)  # b=0 -> +1, b=1 -> -1
    return s @ E


def compute_power(bits: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Power pattern |AF|^2, shape (B, n_angles)."""
    af = compute_af(bits, E)
    return np.abs(af) ** 2


def full_power(bits: np.ndarray, E: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Chunked (memory-safe) power pattern for large batches."""
    flat = _flatten_bits(bits, E.shape[0])
    s = 1.0 - 2.0 * flat.astype(np.float64)
    out = np.empty((flat.shape[0], E.shape[1]), dtype=np.float64)
    for start in range(0, flat.shape[0], chunk):
        stop = min(start + chunk, flat.shape[0])
        af = s[start:stop] @ E
        out[start:stop] = np.abs(af) ** 2
    return out


# ---------------------------------------------------------------------------
# Physical metrics
# ---------------------------------------------------------------------------


def pattern_metrics(power: np.ndarray, num_cells: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (rcsr_db, uniformity) for a batch of power patterns.

    rcsr_db:
        Maximal RCS reduction w.r.t. a PEC surface of identical size. The PEC
        (all bits 0) radiates |AF| = num_cells at broadside, hence its peak
        power is num_cells**2::

            rcsr_db = 10*log10(max |AF_coded|^2 / (num_cells^2))

        A value of -12.5 dB means the specular peak is attenuated by 12.5 dB.
        Negative = attenuation; the positive magnitude |rcsr_db| is what an
        optimizer maximizes.
    uniformity:
        Angular uniformity index in (0, 1] defined as 1 / (1 + cv) where cv is
        the normalized standard deviation (coefficient of variation) of the
        power over the observation grid. uniformity = 1 for a perfectly
        diffuse (delta-flat) pattern; close to 0 for a pencil beam.
    """
    power = np.atleast_2d(power)
    peak = power.max(axis=1)
    rcsr_db = 10.0 * np.log10(peak / float(num_cells) ** 2)
    mean = power.mean(axis=1)
    std = power.std(axis=1)
    cv = std / np.maximum(mean, 1e-300)
    uniformity = 1.0 / (1.0 + cv)
    return rcsr_db, uniformity


def evaluate_patterns(
    bits: np.ndarray,
    E: np.ndarray,
    num_cells: int,
    chunk: int = 512,
    return_power: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Evaluate (rcsr_db, uniformity[, power]) for a (possibly large) batch."""
    power = full_power(bits, E, chunk=chunk)
    rcsr_db, uniformity = pattern_metrics(power, num_cells)
    if return_power:
        return rcsr_db, uniformity, power
    return rcsr_db, uniformity, None


def downsample_power(power: np.ndarray, cfg: Config) -> np.ndarray:
    """Downsample the full power grid to the stored pattern-target resolution.

    1D: (B, 181) -> (B, 91)
    2D: (B, 91*180) -> (B, 31*60) via (theta, phi) strided slicing.
    """
    power = np.atleast_2d(power)
    st, sp = cfg.pattern_strides
    if cfg.is_1d:
        return power[:, ::st].copy()
    n_th, n_ph = cfg.n_theta, cfg.n_phi
    grid = power.reshape(power.shape[0], n_th, n_ph)
    small = grid[:, ::st, ::sp]
    return small.reshape(power.shape[0], -1).copy()


def power_to_grid(power_row: np.ndarray, cfg: Config) -> np.ndarray:
    """Reshape one power vector (n_angles,) to its 2D (theta, phi) grid."""
    if cfg.is_1d:
        return power_row.reshape(cfg.n_theta, 1)
    return power_row.reshape(cfg.n_theta, cfg.n_phi)


def db_pattern(power_row: np.ndarray, num_cells: int, floor_db: float = -40.0) -> np.ndarray:
    """Convert a linear power row to dB normalized to the PEC peak."""
    ref = float(num_cells) ** 2
    db = 10.0 * np.log10(np.maximum(power_row, 1e-300) / ref)
    return np.maximum(db, floor_db)
