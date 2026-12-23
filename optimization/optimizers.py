"""Optimization of 1-bit metasurface patterns for RCS reduction.

Two strategies are implemented and compared:

1. ``genetic_algorithm``: a classic population-based optimizer evaluated
   directly with the exact NumPy physics simulator (steering-matrix product).
2. ``surrogate_assisted_optimization``: an AI-accelerized evolutionary
   search that scores tens of thousands of candidates with the trained
   neural network, then systematically re-validates the top-K candidates
   with the exact simulator so the final reported pattern is physically
   exact.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from config import Config, get_device
from physics.array_factor import build_phase_matrix, full_power, pattern_metrics
from physics.exact_judge import penalized_dmax


@dataclass
class OptimizationResult:
    """Outcome of one optimization run."""

    name: str
    best_bits: np.ndarray
    rcsr_db: float
    rcsr_db_abs: float
    uniformity: float
    elapsed_s: float
    physics_evals: int
    surrogate_evals: int = 0
    history: List[float] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.name:<28s} RCSR={self.rcsr_db:7.2f} dB "
            f"(|RCSR|={self.rcsr_db_abs:6.2f} dB)  uniformity={self.uniformity:.3f}  "
            f"time={self.elapsed_s:7.2f}s  physics_evals={self.physics_evals}  "
            f"surrogate_evals={self.surrogate_evals}"
        )


# ---------------------------------------------------------------------------
# Exact physics evaluation (vectorized over a whole population)
# ---------------------------------------------------------------------------
def physics_rcsr(bits: np.ndarray, E: np.ndarray, num_cells: int, chunk: int = 512) -> np.ndarray:
    """Exact RCSR (dB) of a batch of patterns (lower = better diffusion)."""
    power = full_power(bits, E, chunk=chunk)
    rcsr, _ = pattern_metrics(power, num_cells)
    return rcsr


# ---------------------------------------------------------------------------
# Genetic algorithm (classic baseline)
# ---------------------------------------------------------------------------
def genetic_algorithm(
    cfg: Config,
    E: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> OptimizationResult:
    """Tournament-selection GA with uniform crossover and bit mutation."""
    if E is None:
        E = build_phase_matrix(cfg)
    rng = rng or np.random.default_rng(cfg.opt.seed + 1)
    o = cfg.opt
    cells = cfg.num_cells
    pop_size, gens = o.ga_population, o.ga_generations

    population = rng.integers(0, 2, size=(pop_size, cells)).astype(np.int8)
    fitness = physics_rcsr(population, E, cfg.num_cells, chunk=pop_size)  # minimize

    history: List[float] = [float(fitness.min())]
    best_idx = int(np.argmin(fitness))
    best_bits, best_fit = population[best_idx].copy(), float(fitness[best_idx])

    total_evals = pop_size
    for _ in range(gens):
        # Tournament selection.
        parents = np.empty_like(population)
        for i in range(pop_size):
            cand = rng.integers(0, pop_size, size=o.ga_tournament_k)
            winner = cand[np.argmin(fitness[cand])]
            parents[i] = population[winner]

        # Uniform crossover.
        children = parents.copy()
        for i in range(0, pop_size - 1, 2):
            if rng.random() < o.ga_crossover_rate:
                mask = rng.random(cells) < 0.5
                a, b = children[i].copy(), children[i + 1].copy()
                children[i][mask] = b[mask]
                children[i + 1][mask] = a[mask]

        # Bit-flip mutation.
        flip = rng.random(children.shape) < o.ga_mutation_rate
        children = np.where(flip, 1 - children, children).astype(np.int8)

        # Elitism: keep the current best.
        children[0] = best_bits

        population = children
        fitness = physics_rcsr(population, E, cfg.num_cells, chunk=pop_size)
        total_evals += pop_size

        idx = int(np.argmin(fitness))
        if fitness[idx] < best_fit:
            best_fit = float(fitness[idx])
            best_bits = population[idx].copy()
        history.append(float(best_fit))

    power = full_power(best_bits[None, :], E)[0]
    rcsr, unif = pattern_metrics(power[None, :], cfg.num_cells)
    shape = cfg.grid_shape
    return OptimizationResult(
        name="Genetic Algorithm (exact physics)",
        best_bits=best_bits.reshape(shape),
        rcsr_db=float(rcsr[0]),
        rcsr_db_abs=abs(float(rcsr[0])),
        uniformity=float(unif[0]),
        elapsed_s=0.0,  # set by compare_optimizers
        physics_evals=total_evals,
        history=history,
    )


# ---------------------------------------------------------------------------
# Surrogate-assisted optimization (AI-accelerated)
# ---------------------------------------------------------------------------
def _surrogate_score(
    model: torch.nn.Module,
    bits: np.ndarray,
    normalizer,
    device: torch.device,
    batch: int = 1024,
) -> np.ndarray:
    """Predicted (normalized) RCSR for a batch of patterns; lower is better.

    The normalizer is a monotonic affine map, so ranking on the normalized
    prediction is equivalent to ranking on the physical RCSR in dB.
    """
    x_np = (1.0 - 2.0 * bits.astype(np.float32)).astype(np.float32)
    x = torch.from_numpy(x_np)
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, x.shape[0], batch):
            rcsr_pred, _, _ = model(x[i : i + batch].to(device))
            preds.append(rcsr_pred.cpu().numpy())
    return np.concatenate(preds)


def surrogate_assisted_optimization(
    cfg: Config,
    model: torch.nn.Module,
    normalizer,
    E: Optional[np.ndarray] = None,
    device: torch.device | None = None,
    rng: Optional[np.random.Generator] = None,
) -> OptimizationResult:
    """Evolutionary search scored by the NN + exact re-validation of top-K.

    Stage 1: score ``sa_pool`` random candidates with the surrogate, keep an
    elite set. Stage 2: mutate elites (and inject fresh random patterns),
    re-score with the surrogate, iterate ``sa_rounds`` times. Stage 3: take
    the top-K candidates and evaluate them with the exact simulator; the
    returned pattern is the physics-exact best of the top-K.
    """
    if E is None:
        E = build_phase_matrix(cfg)
    device = device or get_device()
    rng = rng or np.random.default_rng(cfg.opt.seed + 2)
    o = cfg.opt
    cells = cfg.num_cells
    model = model.to(device).eval()

    n_surrogate_evals = 0
    start = time.perf_counter()

    def random_pool(n: int) -> np.ndarray:
        return rng.integers(0, 2, size=(n, cells)).astype(np.int8)

    # Stage 1: initial pool = analytic warm starts + random candidates.
    from physics.benchmarks import benchmark_patterns

    warm = [b.reshape(-1) for b in benchmark_patterns(cfg).values()]
    pool = np.concatenate(
        [np.stack(warm).astype(np.int8), random_pool(o.sa_pool - len(warm))], axis=0
    ).astype(np.int8)
    scores = _surrogate_score(model, pool, normalizer, device)
    n_surrogate_evals += pool.shape[0]
    order = np.argsort(scores)
    elite = pool[order[: o.sa_elite]].copy()
    elite_scores = scores[order[: o.sa_elite]]

    # Stage 2: evolutionary rounds on the surrogate.
    n_flips = max(1, int(round(o.sa_flip_fraction * cells)))
    for _ in range(o.sa_rounds):
        n_mut = int(o.sa_pool * (1.0 - o.sa_new_random_frac))
        n_new = o.sa_pool - n_mut
        parents = elite[rng.integers(0, elite.shape[0], size=n_mut)]
        mutants = parents.copy()
        rows = rng.integers(0, cells, size=(n_mut, n_flips))
        for r, cols in zip(range(n_mut), rows):
            mutants[r, cols] = 1 - mutants[r, cols]
        candidates = np.concatenate(
            [mutants.astype(np.int8), random_pool(n_new)], axis=0
        ).astype(np.int8)
        scores = _surrogate_score(model, candidates, normalizer, device)
        n_surrogate_evals += candidates.shape[0]
        merged = np.concatenate([elite, candidates], axis=0)
        merged_scores = np.concatenate([elite_scores, scores])
        order = np.argsort(merged_scores)[: o.sa_elite]
        elite = merged[order].copy()
        elite_scores = merged_scores[order]

    # Stage 3: exact physics re-validation of the top-K.
    topk = elite[np.argsort(elite_scores)[: o.sa_topk]]
    rcsr_true = physics_rcsr(topk, E, cfg.num_cells, chunk=o.sa_topk)
    best_local = int(np.argmin(rcsr_true))
    best_bits = topk[best_local].copy()

    elapsed = time.perf_counter() - start

    power = full_power(best_bits[None, :], E)[0]
    rcsr, unif = pattern_metrics(power[None, :], cfg.num_cells)
    return OptimizationResult(
        name="Surrogate-Assisted (AI + re-validation)",
        best_bits=best_bits.reshape(cfg.grid_shape),
        rcsr_db=float(rcsr[0]),
        rcsr_db_abs=abs(float(rcsr[0])),
        uniformity=float(unif[0]),
        elapsed_s=elapsed,
        physics_evals=o.sa_topk,
        surrogate_evals=n_surrogate_evals,
        history=[float(rcsr_true.min())],
    )


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def compare_optimizers(
    cfg: Config,
    model: Optional[torch.nn.Module] = None,
    normalizer=None,
    device: torch.device | None = None,
    E: Optional[np.ndarray] = None,
) -> Dict[str, OptimizationResult]:
    """Run both optimizers on the same problem and report time / RCSR.

    Returns a dict with keys ``ga`` and ``surrogate``. If ``model`` is None
    only the genetic algorithm is run.
    """
    if E is None:
        E = build_phase_matrix(cfg)
    device = device or get_device()

    ga_start = time.perf_counter()
    ga = genetic_algorithm(cfg, E=E)
    ga.elapsed_s = time.perf_counter() - ga_start

    results: Dict[str, OptimizationResult] = {"ga": ga}
    if model is not None and normalizer is not None:
        results["surrogate"] = surrogate_assisted_optimization(
            cfg, model, normalizer, E=E, device=device
        )
    return results



# ---------------------------------------------------------------------------
# Exact-judge GA (partner metrics: Dmax / eta_vis / PeakRed) + warm start
# ---------------------------------------------------------------------------
@dataclass
class ExactOptResult:
    """Outcome of one GA run scored by the exact partner-style judge."""

    name: str
    best_bits: np.ndarray                     # grid-shaped bits {0,1}
    dmax_db: float
    peak_reduction_db: float
    eta_vis: float
    elapsed_s: float
    physics_evals: int
    feasible: bool                             # eta_vis >= judge threshold
    history_evals: List[int] = field(default_factory=list)
    history_dmax: List[float] = field(default_factory=list)
    warmstart: Optional[List[str]] = None     # names of the seeded codes

    def summary(self) -> str:
        return (
            f"{self.name:<36s} Dmax={self.dmax_db:7.2f} dB  PeakRed={self.peak_reduction_db:7.2f} dB  "
            f"eta_vis={self.eta_vis:.3f}  time={self.elapsed_s:7.2f}s  "
            f"physics_evals={self.physics_evals}  feasible={self.feasible}"
        )


def _block_mask(shape, rng: np.random.Generator) -> np.ndarray:
    """Masque de croisement par blocs (aplati) : un rectangle aleatoire en 2D,
    un segment aleatoire en 1D. Echanger un bloc conserve la structure locale
    des deux parents, contrairement au croisement uniforme bit a bit."""
    mask = np.zeros(shape, dtype=bool)
    if len(shape) == 1:
        a, b = sorted(rng.integers(0, shape[0] + 1, size=2))
        mask[a:b] = True
    else:
        r0, r1 = sorted(rng.integers(0, shape[0] + 1, size=2))
        c0, c1 = sorted(rng.integers(0, shape[1] + 1, size=2))
        mask[r0:r1, c0:c1] = True
    return mask.ravel()


def genetic_algorithm_exact(
    cfg: Config,
    judge,
    rng: Optional[np.random.Generator] = None,
    init_population: Optional[np.ndarray] = None,
    init_names: Optional[List[str]] = None,
    pop_size: Optional[int] = None,
    gens: Optional[int] = None,
    name: str = "GA (juge exact)",
) -> ExactOptResult:
    """Tournament GA minimizing the exact-judge score (Dmax penalized under eta_vis).

    Identical dynamics as :func:`genetic_algorithm` (tournament selection,
    uniform crossover, bit mutation, elitism); only the fitness function and the
    optional initial population differ, which keeps the comparison between a
    random start and an NN1 warm start strictly budget-fair.
    """
    rng = rng or np.random.default_rng(cfg.opt.seed + 1)
    o = cfg.opt
    pop_size = int(pop_size or o.ga_population)
    gens = int(gens if gens is not None else o.ga_generations)
    cells = cfg.num_cells
    seuil = judge.seuil_eta
    evaluate = judge.evaluate_chunked if hasattr(judge, "evaluate_chunked") else judge.evaluate

    population = (
        np.asarray(init_population, dtype=np.int8).reshape(pop_size, cells).copy()
        if init_population is not None
        else rng.integers(0, 2, size=(pop_size, cells)).astype(np.int8)
    )
    met = evaluate(population)
    fitness = penalized_dmax(np.asarray(met.dmax_db), np.asarray(met.eta_vis), seuil)
    total_evals = pop_size

    def best_feasible(met_j) -> Tuple[int, float, bool]:
        ok = np.asarray(met_j.eta_vis) >= seuil
        if ok.any():
            cand = np.flatnonzero(ok)
            j = int(cand[np.argmin(np.asarray(met_j.dmax_db)[cand])])
            return j, float(met_j.dmax_db[j]), True
        j = int(np.argmin(np.asarray(met_j.dmax_db)))
        return j, float(met_j.dmax_db[j]), False

    idx, best_dmax, feasible = best_feasible(met)
    best_bits = population[idx].copy()
    history_evals, history_dmax = [pop_size], [best_dmax]

    for _ in range(gens):
        parents = np.empty_like(population)
        for i in range(pop_size):
            cand = rng.integers(0, pop_size, size=o.ga_tournament_k)
            winner = cand[np.argmin(fitness[cand])]
            parents[i] = population[winner]

        children = parents.copy()
        for i in range(0, pop_size - 1, 2):
            if rng.random() < o.ga_crossover_rate:
                if o.ga_crossover_mode == "block":
                    mask = _block_mask(cfg.grid_shape, rng)
                else:
                    mask = rng.random(cells) < 0.5
                a, b = children[i].copy(), children[i + 1].copy()
                children[i][mask] = b[mask]
                children[i + 1][mask] = a[mask]

        if o.ga_mutation_bits > 0:
            # Quelques bits seulement par enfant : on garde la structure des bons codes.
            for i in range(pop_size):
                k = int(rng.integers(1, o.ga_mutation_bits + 1))
                pos = rng.choice(cells, size=k, replace=False)
                children[i, pos] = 1 - children[i, pos]
        else:
            flip = rng.random(children.shape) < o.ga_mutation_rate
            children = np.where(flip, 1 - children, children).astype(np.int8)

        # Elitism: keep the n_elite best-scoring individuals unchanged.
        n_el = max(1, min(int(o.ga_n_elite), pop_size))
        for e, idx_e in enumerate(np.argsort(fitness)[:n_el]):
            children[e] = population[int(idx_e)]

        population = children
        met = evaluate(population)
        fitness = penalized_dmax(np.asarray(met.dmax_db), np.asarray(met.eta_vis), seuil)
        total_evals += pop_size

        j, dmax, feas = best_feasible(met)
        if feas and (not feasible or dmax < best_dmax):
            best_dmax, best_bits, feasible = dmax, population[j].copy(), feas
        history_evals.append(total_evals)
        history_dmax.append(best_dmax)

    met = evaluate(best_bits[None, :])
    return ExactOptResult(
        name=name,
        best_bits=np.asarray(best_bits).reshape(cfg.grid_shape).astype(np.uint8),
        dmax_db=float(met.dmax_db[0]),
        peak_reduction_db=float(met.peak_reduction_db[0]),
        eta_vis=float(met.eta_vis[0]),
        elapsed_s=0.0,  # set by the caller for fair timing boundaries
        physics_evals=total_evals,
        feasible=bool(float(met.eta_vis[0]) >= seuil),
        history_evals=history_evals,
        history_dmax=history_dmax,
        warmstart=init_names,
    )
