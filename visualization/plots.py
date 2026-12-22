"""Matplotlib figure generation (300 DPI, publication-ready).

All figures are written under ``outputs/figures/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from config import Config, FIGURE_DIR, ensure_output_dirs
from physics.array_factor import (
    db_pattern,
    full_power,
    phi_grid_2d,
    power_to_grid,
    theta_grid_1d,
    theta_grid_2d,
)

DPI = 300


def _figure_path(name: str) -> Path:
    ensure_output_dirs()
    return FIGURE_DIR / name


# ---------------------------------------------------------------------------
# 1. Training curves + prediction scatter
# ---------------------------------------------------------------------------
def plot_training_curves(
    history,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    r2: float,
    out: str = "training_curves.png",
) -> Path:
    """Loss curves (log scale) and NN-prediction vs exact-physics scatter."""
    path = _figure_path(out)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax: Axes = axes[0]
    epochs = np.arange(1, len(history.train_losses) + 1)
    ax.semilogy(epochs, history.train_losses, label="Train loss", color="tab:blue")
    ax.semilogy(epochs, history.val_losses, label="Val loss", color="tab:orange")
    ax.axvline(history.best_epoch, color="gray", ls="--", lw=1, label=f"Best epoch ({history.best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted multi-task MSE (log)")
    ax.set_title("Training / validation loss")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    ax.scatter(y_true, y_pred, s=8, alpha=0.4, color="tab:blue", edgecolors="none")
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.2, label="y = x")
    ax.set_xlabel("Exact physics RCSR (dB)")
    ax.set_ylabel("Surrogate-predicted RCSR (dB)")
    ax.set_title(f"Prediction vs ground truth  (R2 = {r2:.3f})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 2. Pattern comparison (1D)
# ---------------------------------------------------------------------------
def plot_pattern_comparison_1d(
    cfg: Config,
    E: np.ndarray,
    curves: Dict[str, np.ndarray],
    out: str = "pattern_comparison_1d.png",
) -> Path:
    """Radiation patterns (dB) of PEC / benchmarks / optimized pattern."""
    path = _figure_path(out)
    theta = np.rad2deg(theta_grid_1d(cfg.n_theta))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, power in curves.items():
        db = db_pattern(np.asarray(power).reshape(-1), cfg.num_cells)
        ax.plot(theta, db, label=name, lw=1.2)
    ax.set_xlabel(r"$\theta$ (deg)")
    ax.set_ylabel(r"Normalized power (dB, ref = PEC peak)")
    ax.set_title("1D radiation patterns")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-45, 3)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 3. Pattern comparison (2D)
# ---------------------------------------------------------------------------
def plot_pattern_comparison_2d(
    cfg: Config,
    maps: Dict[str, np.ndarray],
    out: str = "pattern_comparison_2d.png",
) -> Path:
    """(theta, phi) power maps in dB for PEC / benchmark / optimized."""
    path = _figure_path(out)
    names = list(maps.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8),
                             subplot_kw={"aspect": "auto"})
    if len(names) == 1:
        axes = [axes]
    theta = np.rad2deg(theta_grid_2d(cfg.n_theta))
    phi = np.rad2deg(phi_grid_2d(cfg.n_phi))
    for ax, name in zip(axes, names):
        grid = power_to_grid(np.asarray(maps[name]).reshape(-1), cfg)  # (n_theta, n_phi)
        db = 10.0 * np.log10(np.maximum(grid, 1e-300) / cfg.num_cells**2)
        db = np.maximum(db, -45.0)
        im = ax.imshow(
            db.T,
            origin="lower",
            extent=[theta[0], theta[-1], phi[0], phi[-1]],
            aspect="auto",
            cmap="viridis",
            vmin=-45,
            vmax=0,
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(r"$\theta$ (deg)")
    axes[0].set_ylabel(r"$\varphi$ (deg)")
    fig.colorbar(im, ax=axes, label="dB (ref = PEC peak)", shrink=0.9)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 4. Optimal metasurface + diffusion map
# ---------------------------------------------------------------------------
def plot_optimal_metasurface(
    cfg: Config,
    bits: np.ndarray,
    E: np.ndarray,
    out: str = "optimal_metasurface.png",
) -> Path:
    """Binary layout of the optimized pattern and its diffusion diagram."""
    path = _figure_path(out)
    if cfg.is_1d:
        fig, axes = plt.subplots(2, 1, figsize=(8, 6))
        axes[0].step(np.arange(cfg.size), bits, where="mid", color="tab:blue")
        axes[0].set_yticks([0, 1])
        axes[0].set_yticklabels([r"$0$", r"$\pi$"])
        axes[0].set_xlabel("Cell index n")
        axes[0].set_title("Optimized 1-bit coding")
        axes[0].grid(True, alpha=0.3)
        theta = np.rad2deg(theta_grid_1d(cfg.n_theta))
        power = full_power(np.asarray(bits).reshape(1, -1), E)[0]
        axes[1].plot(theta, db_pattern(power, cfg.num_cells), color="tab:red")
        axes[1].set_xlabel(r"$\theta$ (deg)")
        axes[1].set_ylabel("dB (ref = PEC peak)")
        axes[1].set_title("Diffusion pattern of the optimized surface")
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim(-45, 3)
    else:
        fig = plt.figure(figsize=(11, 4.5))
        ax_map = fig.add_subplot(1, 2, 1)
        ax_map.imshow(bits, cmap="gray", vmin=0, vmax=1)
        ax_map.set_title("Optimized 1-bit coding (0 = phase 0, 1 = phase $\\pi$)")
        ax_map.set_xlabel("Cell index n")
        ax_map.set_ylabel("Cell index m")

        ax_pol = fig.add_subplot(1, 2, 2, projection="polar")
        power = full_power(np.asarray(bits).reshape(1, -1), E)[0]
        grid = db_pattern(power, cfg.num_cells).reshape(cfg.n_theta, cfg.n_phi)
        theta = theta_grid_2d(cfg.n_theta)
        phi = phi_grid_2d(cfg.n_phi)
        tt, pp = np.meshgrid(theta, phi, indexing="ij")
        mesh = ax_pol.pcolormesh(pp, tt, grid, cmap="viridis", vmin=-45, vmax=0, shading="auto")
        ax_pol.set_title("Diffusion pattern $(\\theta, \\varphi)$ [dB]", va="bottom")
        fig.colorbar(mesh, ax=ax_pol, label="dB (ref = PEC peak)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 5. Optimizer comparison
# ---------------------------------------------------------------------------
def plot_optimization_comparison(
    results: Sequence,
    out: str = "optimizer_comparison.png",
) -> Path:
    """Bar chart of |RCSR| (dB) and wall-clock time per optimizer."""
    path = _figure_path(out)
    names = [r.name for r in results]
    rcsr = [r.rcsr_db_abs for r in results]
    times = [max(r.elapsed_s, 1e-3) for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(names, rcsr, color=["tab:blue", "tab:green"][: len(names)])
    axes[0].set_ylabel("|RCSR| (dB)")
    axes[0].set_title("Achieved RCS reduction")
    axes[0].tick_params(axis="x", labelrotation=15)
    axes[1].bar(names, times, color=["tab:blue", "tab:green"][: len(names)])
    axes[1].set_ylabel("Time (s, log)")
    axes[1].set_yscale("log")
    axes[1].set_title("Total optimization time")
    axes[1].tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
