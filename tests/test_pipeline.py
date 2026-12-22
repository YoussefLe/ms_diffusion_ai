"""End-to-end unit tests for the ms_diffusion_ai pipeline.

Run with ``pytest`` from the ``ms_diffusion_ai`` directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Make sure the package root (ms_diffusion_ai/) is importable regardless of
# the pytest invocation directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config, get_device, seed_everything
from models.surrogate import build_model
from models.train import build_dataloaders, evaluate_on_test, measure_speedup, Trainer
from optimization.optimizers import (
    compare_optimizers,
    genetic_algorithm,
    surrogate_assisted_optimization,
)
from physics.array_factor import build_phase_matrix, full_power, pattern_metrics
from physics.benchmarks import build_benchmarks, checkerboard_bits, pec_bits

DEVICE = get_device()


def small_cfg(mode: str = "1D", size: int = 8, samples: int = 96, epochs: int = 2) -> Config:
    """Small configuration used by the fast pipeline tests."""
    return Config.create(mode, size, samples=samples, model="cnn", epochs=epochs, batch_size=32)


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
class TestPhysics:
    def test_pec_peak_1d(self) -> None:
        """PEC (all phases 0) of N cells radiates |AF|^2 = N^2 at broadside."""
        cfg = small_cfg("1D", size=16)
        E = build_phase_matrix(cfg)
        power = full_power(pec_bits(cfg), E)[0]
        assert np.isclose(power.max(), cfg.num_cells**2)
        # Broadside (theta = 0) is the middle of the 181-point grid.
        assert np.isclose(power[cfg.n_theta // 2], cfg.num_cells**2)

    def test_pec_peak_2d(self) -> None:
        """PEC MxN surface radiates |AF|^2 = (M*N)^2 at theta = 0."""
        cfg = small_cfg("2D", size=4)
        E = build_phase_matrix(cfg)
        power = full_power(pec_bits(cfg), E)[0]
        assert np.isclose(power.max(), cfg.num_cells**2)
        # theta = 0 is index 0 of the 2D theta grid, for every phi.
        assert np.allclose(power.reshape(cfg.n_theta, cfg.n_phi)[0], cfg.num_cells**2)

    def test_power_pattern_symmetry_1d(self) -> None:
        """|AF(theta)| = |AF(-theta)| (complex-conjugate property)."""
        cfg = small_cfg("1D", size=16)
        E = build_phase_matrix(cfg)
        rng = np.random.default_rng(0)
        bits = rng.integers(0, 2, size=(4, cfg.num_cells)).astype(np.int8)
        power = full_power(bits, E)
        assert np.allclose(power, power[:, ::-1], rtol=1e-9, atol=1e-9)

    def test_power_pattern_symmetry_2d(self) -> None:
        """|AF(phi)| = |AF(2*pi - phi)| for a column-mirrored pattern."""
        cfg = small_cfg("2D", size=4)
        E = build_phase_matrix(cfg)
        rng = np.random.default_rng(1)
        m, n = cfg.grid_shape
        half = rng.integers(0, 2, size=(m, (n + 1) // 2)).astype(np.int8)
        bits = np.concatenate([half, half[:, : n // 2][:, ::-1]], axis=1)
        grid = full_power(bits, E).reshape(cfg.n_theta, cfg.n_phi)
        # The phi grid is uniform over [0, 2*pi) without the endpoint, so the
        # mirrored angle 2*pi - phi_j sits at index (-j) mod n_phi.
        idx = (-np.arange(cfg.n_phi)) % cfg.n_phi
        assert np.allclose(grid, grid[:, idx], rtol=1e-9, atol=1e-9)

    def test_random_patterns_attenuate_specular_peak(self) -> None:
        """A random pattern must reduce the peak w.r.t. PEC (RCSR < 0 dB)."""
        cfg = small_cfg("1D", size=16)
        E = build_phase_matrix(cfg)
        rng = np.random.default_rng(3)
        bits = rng.integers(0, 2, size=(1, cfg.num_cells)).astype(np.int8)
        rcsr, _ = pattern_metrics(full_power(bits, E), cfg.num_cells)
        assert rcsr[0] < 0.0

    def test_benchmarks_evaluate(self) -> None:
        cfg = small_cfg("1D", size=16)
        results = build_benchmarks(cfg)
        assert set(results) >= {"PEC", "Checkerboard", "Barker13", "Golay8"}
        assert results["PEC"]["rcsr_db"] == pytest.approx(0.0, abs=1e-9)
        assert results["PseudoRandom"]["rcsr_db"] < 0.0
        # Note: in 1D with d = lambda/2 the alternating checkerboard has
        # endfire grating lobes (theta = +/-90 deg) so its RCSR is ~0 dB.
        assert results["Checkerboard"]["rcsr_db"] <= 1e-9


# ---------------------------------------------------------------------------
# Surrogate models
# ---------------------------------------------------------------------------
class TestSurrogateModels:
    def _check_shapes(self, cfg: Config, model_name: str) -> None:
        model = build_model(cfg, model_name).to(DEVICE).eval()
        b = 7
        x = torch.from_numpy(
            (1.0 - 2.0 * np.random.default_rng(0).integers(0, 2, (b, cfg.num_cells)).astype(np.float32))
        ).to(DEVICE)
        with torch.no_grad():
            rcsr, unif, pattern = model(x)
        assert rcsr.shape == (b,)
        assert unif.shape == (b,)
        assert pattern.shape == (b, cfg.pattern_dim)
        assert torch.isfinite(rcsr).all() and torch.isfinite(unif).all()

    def test_mlp_shapes_1d(self) -> None:
        self._check_shapes(small_cfg("1D", size=16), "mlp")

    def test_mlp_shapes_2d(self) -> None:
        self._check_shapes(small_cfg("2D", size=8), "mlp")

    def test_cnn_shapes_1d(self) -> None:
        self._check_shapes(small_cfg("1D", size=32), "cnn")

    def test_cnn_shapes_2d(self) -> None:
        self._check_shapes(small_cfg("2D", size=8), "cnn")


# ---------------------------------------------------------------------------
# Training + optimization end to end (mini dataset)
# ---------------------------------------------------------------------------
class TestPipelineEndToEnd:
    def test_train_and_optimize(self) -> None:
        from dataset.generate_data import generate_dataset

        seed_everything(123)
        cfg = small_cfg("1D", size=8, samples=96, epochs=2)
        data = generate_dataset(cfg)
        assert data["bits"].shape == (96, 8)
        assert data["pattern"].shape == (96, cfg.pattern_dim)
        assert data["rcsr_db"].shape == (96,)
        assert np.isfinite(data["rcsr_db"]).all()

        # Split (leak-free) + one training pass.
        train_loader, val_loader, test_loader, norm = build_dataloaders(data, cfg)
        model = build_model(cfg, "cnn")
        trainer = Trainer(cfg, device=DEVICE)
        history = trainer.fit(model, train_loader, val_loader)
        assert len(history.train_losses) == len(history.val_losses) >= 1
        assert all(torch.isfinite(p).all() for p in model.parameters())

        # Test evaluation runs and returns finite metrics.
        metrics = evaluate_on_test(model, test_loader, norm, device=DEVICE)
        assert np.isfinite(metrics["rcsr"]["MAE"])

        # Speedup measurement is positive and finite.
        speedup = measure_speedup(model, cfg, device=DEVICE, n_samples=128, batch=64)
        assert np.isfinite(speedup) and speedup > 0.0

        # Optimizers run and return physically valid results.
        results = compare_optimizers(cfg, model=model, normalizer=norm, device=DEVICE)
        for result in results.values():
            assert result.rcsr_db <= 1e-6  # never above the PEC reference
            assert result.rcsr_db_abs >= 0.0
            assert np.isin(result.best_bits, (0, 1)).all()

        sa = surrogate_assisted_optimization(cfg, model, norm, device=DEVICE)
        assert sa.physics_evals > 0 and sa.surrogate_evals > 0

        ga = genetic_algorithm(cfg)
        assert ga.physics_evals >= cfg.opt.ga_population
