"""Generation of a balanced metasurface-pattern dataset.

The dataset mixes three families of binary patterns so the surrogate sees
both uncorrelated and spatially correlated configurations:

* ``random``     : i.i.d. Bernoulli(0.5) bits.
* ``blocks``     : spatially correlated blocks (random run lengths in 1D,
                   random rectangular blocks in 2D).
* ``symmetric``  : random half-pattern mirrored (1D mirror, 2D column mirror).

For every pattern we compute with the exact simulator:
* the downsampled normalized radiation pattern (flattened target vector),
* the scalar targets ``rcsr_db`` (max RCS reduction vs PEC, dB) and
  ``uniformity`` (angular uniformity index).

Data is saved as a single ``.npz`` archive under ``outputs/data/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from tqdm import tqdm

from config import Config, DATA_DIR, ensure_output_dirs
from physics.array_factor import (
    build_phase_matrix,
    downsample_power,
    full_power,
    pattern_metrics,
)

# ---------------------------------------------------------------------------
# Pattern families
# ---------------------------------------------------------------------------


def sample_random(rng: np.random.Generator, shape: tuple) -> np.ndarray:
    """Uniform Bernoulli(0.5) pattern."""
    return rng.integers(0, 2, size=shape).astype(np.int8)


def _run_lengths(rng: np.random.Generator, n: int, min_len: int = 2, max_len: int = 5) -> np.ndarray:
    """Random bit sequence with correlated runs of length 2..5."""
    bits = np.empty(n, dtype=np.int8)
    pos = 0
    while pos < n:
        length = int(rng.integers(min_len, max_len + 1))
        value = int(rng.integers(0, 2))
        bits[pos : pos + length] = value
        pos += length
    return bits


def sample_blocks_1d(rng: np.random.Generator, n: int) -> np.ndarray:
    return _run_lengths(rng, n)


def sample_blocks_2d(rng: np.random.Generator, shape: tuple) -> np.ndarray:
    """Random rectangular blocks: grid partition with random block bits."""
    m, n = shape
    rows = [0] + sorted(rng.integers(1, m, size=int(rng.integers(1, max(2, m // 2)))).tolist()) + [m]
    cols = [0] + sorted(rng.integers(1, n, size=int(rng.integers(1, max(2, n // 2)))).tolist()) + [n]
    rows = sorted(set(rows))
    cols = sorted(set(cols))
    bits = np.zeros(shape, dtype=np.int8)
    for i in range(len(rows) - 1):
        for j in range(len(cols) - 1):
            bits[rows[i] : rows[i + 1], cols[j] : cols[j + 1]] = rng.integers(0, 2)
    return bits


def sample_symmetric_1d(rng: np.random.Generator, n: int) -> np.ndarray:
    half = rng.integers(0, 2, size=(n + 1) // 2).astype(np.int8)
    return np.concatenate([half, half[::-1][: n // 2]]).astype(np.int8)


def sample_symmetric_2d(rng: np.random.Generator, shape: tuple) -> np.ndarray:
    m, n = shape
    half = rng.integers(0, 2, size=(m, (n + 1) // 2)).astype(np.int8)
    mirrored = half[:, : n // 2][:, ::-1]
    return np.concatenate([half, mirrored], axis=1).astype(np.int8)


def sample_pattern(rng: np.random.Generator, cfg: Config, kind: str) -> np.ndarray:
    """Draw one pattern of the requested family with the config grid shape."""
    shape = cfg.grid_shape
    if kind == "random":
        return sample_random(rng, shape)
    if kind == "blocks":
        return sample_blocks_1d(rng, shape[0]) if cfg.is_1d else sample_blocks_2d(rng, shape)
    if kind == "symmetric":
        return sample_symmetric_1d(rng, shape[0]) if cfg.is_1d else sample_symmetric_2d(rng, shape)
    raise ValueError(f"unknown pattern family {kind!r}")


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------


def generate_dataset(cfg: Config) -> Dict[str, np.ndarray]:
    """Generate the full dataset (patterns + targets) for the given config.

    Returns a dict with keys ``bits`` (samples, cells) int8, ``rcsr_db``,
    ``uniformity`` (samples,) float32, ``pattern`` (samples, pattern_dim)
    float32 and ``kinds`` (samples,) str.
    """
    ensure_output_dirs()
    E = build_phase_matrix(cfg)
    n_samples = cfg.data.samples
    chunk = cfg.data.chunk_size

    d = cfg.data
    fr, fb, fs = d.frac_random, d.frac_blocks, d.frac_symmetric
    if abs(fr + fb + fs - 1.0) > 1e-9:
        raise ValueError("pattern-family fractions must sum to 1")

    rng = np.random.default_rng(d.seed)
    kinds = rng.choice(np.array(["random", "blocks", "symmetric"]), size=n_samples, p=[fr, fb, fs])

    bits_all = np.empty((n_samples, cfg.num_cells), dtype=np.int8)
    rcsr_all = np.empty(n_samples, dtype=np.float32)
    unif_all = np.empty(n_samples, dtype=np.float32)
    pattern_all = np.empty((n_samples, cfg.pattern_dim), dtype=np.float32)

    for start in tqdm(range(0, n_samples, chunk), desc="Generating dataset"):
        stop = min(start + chunk, n_samples)
        bits_chunk = np.stack(
            [sample_pattern(rng, cfg, kinds[i]).reshape(-1) for i in range(start, stop)]
        )
        power = full_power(bits_chunk, E, chunk=chunk)
        rcsr, unif = pattern_metrics(power, cfg.num_cells)
        # Normalized (w.r.t. PEC peak) downsampled power pattern as target.
        pattern = downsample_power(power, cfg) / float(cfg.num_cells) ** 2
        bits_all[start:stop] = bits_chunk
        rcsr_all[start:stop] = rcsr.astype(np.float32)
        unif_all[start:stop] = unif.astype(np.float32)
        pattern_all[start:stop] = pattern.astype(np.float32)

    return {
        "bits": bits_all,
        "rcsr_db": rcsr_all,
        "uniformity": unif_all,
        "pattern": pattern_all,
        "kinds": np.asarray(kinds),
    }


def save_dataset(data: Dict[str, np.ndarray], path: Path) -> Path:
    """Save the dataset arrays to a compressed ``.npz`` archive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return path


def load_dataset(path: Path) -> Dict[str, np.ndarray]:
    """Load a dataset archive saved by :func:`save_dataset`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def generate_and_save(cfg: Config) -> Path:
    """Generate the dataset for ``cfg`` and save it to ``outputs/data/``."""
    data = generate_dataset(cfg)
    return save_dataset(data, cfg.data_file())


def load_or_generate(cfg: Config) -> Dict[str, np.ndarray]:
    """Load the dataset for ``cfg`` from disk, generating it if missing."""
    path = cfg.data_file()
    if not path.exists():
        generate_and_save(cfg)
    return load_dataset(path)
