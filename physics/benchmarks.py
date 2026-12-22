"""Analytic benchmark patterns for metasurface diffusion.

Every builder returns a binary pattern (0/1) with the shape of the configured
metasurface. ``build_benchmarks`` evaluates all of them with the exact
simulator and returns their metrics and full power patterns.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from config import Config
from physics.array_factor import (
    build_phase_matrix,
    evaluate_patterns,
    full_power,
    pattern_metrics,
)

# Barker-13 code (as +/-1, '+' = 1).
BARKER13 = [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]

# Length-8 Golay complementary sequence A (as +/-1).
GOLAY8_A = [1, 1, 1, -1, 1, 1, -1, 1]


def _pm_to_bits(seq: list) -> np.ndarray:
    """Convert a +/-1 sequence to 0/1 bits (+1 -> 0, -1 -> 1)."""
    return ((1 - np.asarray(seq, dtype=np.int64)) // 2).astype(np.int8)


def pec_bits(cfg: Config) -> np.ndarray:
    """Perfect electric conductor reference: all phases zero."""
    return np.zeros(cfg.grid_shape, dtype=np.int8)


def beam_steering_bits_1d(n: int, theta0_deg: float = 30.0) -> np.ndarray:
    """1-bit quantized linear phase gradient steering towards theta0.

    The continuous gradient for d = lambda/2 is delta = pi*sin(theta0) per
    element; quantized to 1 bit the n-th cell phase is
    floor(n*sin(theta0)) mod 2.
    """
    n_idx = np.arange(n)
    sin_t0 = np.sin(np.deg2rad(theta0_deg))
    bits = (np.floor(n_idx * sin_t0).astype(np.int64) % 2).astype(np.int8)
    return bits


def checkerboard_bits(cfg: Config) -> np.ndarray:
    """Alternating checkerboard (2D) or alternating sequence (1D)."""
    if cfg.is_1d:
        return (np.arange(cfg.size) % 2).astype(np.int8)
    m, n = cfg.grid_shape
    idx_m = np.arange(m)[:, None]
    idx_n = np.arange(n)[None, :]
    return ((idx_m + idx_n) % 2).astype(np.int8)


def barker_bits(cfg: Config) -> np.ndarray:
    """Barker-13 code repeated to fill the surface (1D grids)."""
    if not cfg.is_1d:
        raise ValueError("Barker codes are defined for 1D surfaces")
    n = cfg.size
    base = np.tile(_pm_to_bits(BARKER13), int(np.ceil(n / len(BARKER13))))
    return base[:n].astype(np.int8)


def golay_bits(cfg: Config) -> np.ndarray:
    """Golay length-8 sequence repeated to fill the surface (1D grids)."""
    if not cfg.is_1d:
        raise ValueError("Golay sequences are defined for 1D surfaces")
    n = cfg.size
    base = np.tile(_pm_to_bits(GOLAY8_A), int(np.ceil(n / len(GOLAY8_A))))
    return base[:n].astype(np.int8)


def pseudorandom_bits(cfg: Config, seed: int = 7) -> np.ndarray:
    """Seeded uniform Bernoulli(0.5) pattern."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=cfg.grid_shape).astype(np.int8)


def benchmark_patterns(cfg: Config) -> Dict[str, np.ndarray]:
    """Return all applicable benchmark patterns for the given config."""
    patterns: Dict[str, np.ndarray] = {
        "PEC": pec_bits(cfg),
        "Checkerboard": checkerboard_bits(cfg),
        "PseudoRandom": pseudorandom_bits(cfg, seed=cfg.opt.seed),
    }
    if cfg.is_1d:
        patterns["BeamSteering30deg"] = beam_steering_bits_1d(cfg.size, 30.0)
        patterns["Barker13"] = barker_bits(cfg)
        patterns["Golay8"] = golay_bits(cfg)
    return patterns


def build_benchmarks(cfg: Config, E: np.ndarray | None = None) -> Dict[str, Dict[str, object]]:
    """Evaluate every benchmark pattern with the exact physics simulator.

    Returns a dict ``name -> {bits, rcsr_db, rcsr_db_abs, uniformity, power}``
    where ``power`` is the full-grid power pattern (n_angles,).
    """
    if E is None:
        E = build_phase_matrix(cfg)
    results: Dict[str, Dict[str, object]] = {}
    for name, bits in benchmark_patterns(cfg).items():
        power = full_power(bits, E)[0]
        rcsr_db, uniformity = pattern_metrics(power[None, :], cfg.num_cells)
        results[name] = {
            "bits": bits,
            "rcsr_db": float(rcsr_db[0]),
            "rcsr_db_abs": float(abs(rcsr_db[0])),
            "uniformity": float(uniformity[0]),
            "power": power,
        }
    return results
