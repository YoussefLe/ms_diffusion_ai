"""Command-line entry point running the full ms_diffusion_ai pipeline.

Examples
--------
    python main.py --mode 1D --size 16 --samples 10000 --model cnn --epochs 50
    python main.py --mode 2D --size 8 --samples 15000 --model cnn --epochs 50
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict

import numpy as np

from config import (
    Config,
    FIGURE_DIR,
    ensure_output_dirs,
    get_device,
    seed_everything,
)
from dataset.generate_data import load_or_generate
from models.train import run_training
from optimization.optimizers import compare_optimizers
from physics.array_factor import build_phase_matrix, full_power
from physics.benchmarks import build_benchmarks
from visualization.plots import (
    plot_optimal_metasurface,
    plot_optimization_comparison,
    plot_pattern_comparison_1d,
    plot_pattern_comparison_2d,
    plot_training_curves,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimizing the diffusion of a 1-bit coded metasurface using AI"
    )
    parser.add_argument("--mode", choices=["1D", "2D"], default="1D", help="metasurface geometry")
    parser.add_argument("--size", type=int, default=16, help="N (1D) or M=N (2D)")
    parser.add_argument("--samples", type=int, default=10000, help="dataset size")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="cnn", help="surrogate architecture")
    parser.add_argument("--epochs", type=int, default=50, help="training epochs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reuse-data", action="store_true",
        help="reuse an existing dataset file instead of regenerating",
    )
    parser.add_argument("--ga-gens", type=int, default=30, help="GA generations")
    parser.add_argument("--sa-pool", type=int, default=4096, help="surrogate candidates per round")
    parser.add_argument("--sa-rounds", type=int, default=6, help="surrogate evolutionary rounds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    seed_everything(args.seed)
    device = get_device()

    cfg = Config.create(
        mode=args.mode,
        size=args.size,
        samples=args.samples,
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )
    cfg = replace(
        cfg,
        opt=replace(
            cfg.opt,
            ga_generations=args.ga_gens,
            sa_pool=args.sa_pool,
            sa_rounds=args.sa_rounds,
        ),
    )
    print(
        f"=== ms_diffusion_ai | mode={cfg.mode} size={cfg.size} "
        f"cells={cfg.num_cells} samples={cfg.data.samples} model={cfg.train.model_name} "
        f"epochs={cfg.train.epochs} device={device} ==="
    )

    # ------------------------------------------------------------------
    # 1. Dataset
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    if args.reuse_data and cfg.data_file().exists():
        print(f"[data] reusing {cfg.data_file()}")
    data = load_or_generate(cfg)
    print(f"[data] {data['bits'].shape[0]} patterns ready ({time.perf_counter() - t0:.1f}s)")

    # ------------------------------------------------------------------
    # 2. Training + evaluation
    # ------------------------------------------------------------------
    training = run_training(cfg, data=data, device=device)
    model: object = training["model"]
    norm = training["normalizer"]
    history = training["history"]
    test_metrics = training["test_metrics"]

    # ------------------------------------------------------------------
    # 3. Benchmarks (exact physics)
    # ------------------------------------------------------------------
    E = build_phase_matrix(cfg)
    benchmarks = build_benchmarks(cfg, E)
    print("\n=== Benchmark patterns (exact physics) ===")
    for name, res in benchmarks.items():
        print(
            f"{name:<20s} RCSR={res['rcsr_db']:7.2f} dB  uniformity={res['uniformity']:.3f}"
        )

    # ------------------------------------------------------------------
    # 4. Optimization: GA baseline vs surrogate-assisted
    # ------------------------------------------------------------------
    print("\n=== Optimization ===")
    results = compare_optimizers(cfg, model=model, normalizer=norm, device=device, E=E)
    for res in results.values():
        print(res.summary())

    ga_res = results["ga"]
    sa_res = results.get("surrogate", ga_res)
    best_res = min(results.values(), key=lambda r: r.rcsr_db)

    # ------------------------------------------------------------------
    # 5. Figures
    # ------------------------------------------------------------------
    print("\n=== Figures ===")
    fig_paths: Dict[str, str] = {}

    p = plot_training_curves(
        history,
        np.asarray(test_metrics["y_true_rcsr"]),
        np.asarray(test_metrics["y_pred_rcsr"]),
        r2=float(test_metrics["rcsr"]["R2"]),
    )
    fig_paths["training"] = str(p)

    patterns_for_plot: Dict[str, np.ndarray] = {
        "PEC": benchmarks["PEC"]["power"],
        "Checkerboard": benchmarks["Checkerboard"]["power"],
        f"Optimized ({best_res.name.split(' (')[0]})": full_power(
            best_res.best_bits.reshape(1, -1), E
        )[0],
    }
    if cfg.is_1d:
        extra = {k: v["power"] for k, v in benchmarks.items() if k in ("Barker13", "Golay8")}
        patterns_for_plot.update(extra)
        p = plot_pattern_comparison_1d(cfg, E, patterns_for_plot)
    else:
        p = plot_pattern_comparison_2d(cfg, patterns_for_plot)
    fig_paths["pattern_comparison"] = str(p)

    p = plot_optimal_metasurface(cfg, best_res.best_bits, E)
    fig_paths["optimal_metasurface"] = str(p)

    p = plot_optimization_comparison(list(results.values()))
    fig_paths["optimizer_comparison"] = str(p)
    for key, path in fig_paths.items():
        print(f"[fig] {key}: {path}")

    # ------------------------------------------------------------------
    # 6. Results summary (JSON)
    # ------------------------------------------------------------------
    summary = {
        "config": {
            "mode": cfg.mode,
            "size": cfg.size,
            "cells": cfg.num_cells,
            "samples": cfg.data.samples,
            "model": cfg.train.model_name,
            "epochs": cfg.train.epochs,
            "device": str(device),
        },
        "test_metrics": {
            "rcsr": {k: float(v) for k, v in test_metrics["rcsr"].items()},
            "uniformity": {k: float(v) for k, v in test_metrics["uniformity"].items()},
        },
        "speedup": float(training["speedup"]),
        "benchmarks": {
            name: {"rcsr_db": res["rcsr_db"], "uniformity": res["uniformity"]}
            for name, res in benchmarks.items()
        },
        "optimization": {
            res.name: {
                "rcsr_db": res.rcsr_db,
                "rcsr_db_abs": res.rcsr_db_abs,
                "uniformity": res.uniformity,
                "elapsed_s": res.elapsed_s,
                "physics_evals": res.physics_evals,
                "surrogate_evals": res.surrogate_evals,
            }
            for res in results.values()
        },
        "figures": fig_paths,
    }
    out_json = FIGURE_DIR.parent / "results.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n[done] summary written to {out_json}")
    print(f"[done] best pattern RCSR = {best_res.rcsr_db:.2f} dB via {best_res.name}")


if __name__ == "__main__":
    main()
